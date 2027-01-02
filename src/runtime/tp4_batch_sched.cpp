#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/kernels_cuda.hpp"
#include "tp4_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unistd.h>

namespace huateng {


// =============================================================================
// TRUE CONTINUOUS BATCHING (C = 1..8 Static CUDA Graph Concurrent Decode!)
// =============================================================================
void Hy41Tp4Runner::record_batch_step_on_rank(int32_t r, int32_t B,
                                              int32_t l_begin, int32_t l_end,
                                              bool do_embed, bool do_head) {
    auto& sp = spec_[r];
    auto stream = streams_[r];
    const float attn_scale = 1.0f / std::sqrt(256.0f);
    const int32_t D = cfg_.hidden_size;
    const int32_t inter_local = moe_inter_loc_;
    const size_t bytes_per_shard = expert_bytes_per_shard_;
    const int32_t* d_tok_ids = d_batch_state_[r]->tok_ids;
    const int32_t* d_pos_B   = d_batch_state_[r]->pos;
    const int32_t* d_slot_B  = d_batch_state_[r]->slot;
    const float*   d_temp    = &d_batch_state_[r]->temperature;
    const uint64_t* d_seed   = &d_batch_state_[r]->seed;
    const int32_t l_lo = std::max<int32_t>(0, l_begin);
    const int32_t l_hi = std::min<int32_t>(cfg_.num_hidden_layers, l_end);

    static const bool s_bprof_env = (std::getenv("HT_BATCH_PROF") != nullptr);
    const bool do_bprof = (r == 0 && s_bprof_env && do_embed && do_head);
    cudaEvent_t bev[12] = {};
    double bms[11] = {};
    if (do_bprof) { for (int i = 0; i < 12; ++i) cudaEventCreate(&bev[i]); }
    auto bmark = [&](int idx) { if (do_bprof) cudaEventRecord(bev[idx], stream); };
    auto bacc = [&](int n) {
        if (!do_bprof) return;
        cudaEventSynchronize(bev[n]);
        for (int i = 0; i < n; ++i) { float dt = 0.0f; cudaEventElapsedTime(&dt, bev[i], bev[i + 1]); bms[i] += dt; }
    };

    if (do_embed) {
        cuda_ops::launch_batched_embed_to_ihc4(
            d_embed_ptr_[r], d_tok_ids, sp.streams_M4D, B, D, stream);
    }

    for (int l = l_lo; l < l_hi; ++l) {
        const auto& w = shards_[r][l];
        const int32_t H_loc = w.local_heads;
        const float rope_theta = (w.attn_type == LayerAttnType::DSA_MLA)
            ? cfg_.rope_theta_dsa : cfg_.rope_theta_swa;
        auto& kv = kv_caches_[r]->layer(l);
        const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);
        const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
        const int32_t qa_rows   = pcie_only_ ? 1024 : 512;
        const int32_t kva_rows  = pcie_only_ ? 576  : 288;
        const uint8_t* slab_base = w.expert_slab_ptr;

        bmark(0);
        if (w.engram.loaded) {
            apply_engram_on_rank(r, l, B, sp.streams_M4D,
                                 d_engram_small_[r]->emb[w.engram.engram_idx][0],
                                 d_engram_small_[r]->mask, false);
        }
        cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
            sp.streams_M4D, w.hc_attn_fn_f16, w.hc_attn_base, w.hc_attn_scale,
            w.input_layernorm, sp.h_post_M4, nullptr, sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
            B, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
        bmark(1);
        cuda_ops::launch_sm75_dp4a_qkv_a_smallM(
            w.q_a_proj_i8, w.q_a_scales, w.kv_a_proj_i8, w.kv_a_scales,
            sp.x_i8_MK, sp.x_sc_M, sp.q_a_fp32, sp.kv_a_fp32, B, qa_rows, kva_rows, D, stream,
            pair_half * 512, 1024, pair_half * 288, 576);
        int8_t* qa_i8 = reinterpret_cast<int8_t*>(sp.concat_M6144);
        float*  qa_sc = sp.lc_down_fp32;
        if (B <= 4) {
            comm_.nvlink_allgather_pair_fp32_qa_norm_quant(
                r, sp.q_a_fp32, 512, sp.kv_a_fp32, 288,
                w.q_a_layernorm, qa_i8, qa_sc, B, cfg_.rms_norm_eps, stream);
        } else {
            comm_.nvlink_allgather_pair_fp32(r, sp.q_a_fp32, 512, sp.kv_a_fp32, 288, B, stream);
            cuda_ops::launch_batched_rmsnorm_fp32_to_i8_g128(
                sp.q_a_fp32, w.q_a_layernorm, qa_i8, qa_sc, B, 1024, cfg_.rms_norm_eps, stream);
        }
        bmark(2);
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            w.q_b_proj_i8, w.q_b_scales, qa_i8, qa_sc, nullptr, sp.q_buf, B, H_loc * 256, 1024, 1, false, stream);

        cuda_ops::launch_multiseq_kv_norm_mrope_store(
            sp.kv_a_fp32, w.kv_a_layernorm, sp.q_buf, B, H_loc,
            static_cast<half*>(kv.kv_latent_vram), d_pos_B, d_slot_B, kv.slot_stride,
            is_swa, rope_theta, cfg_.rms_norm_eps, stream,
            static_cast<half*>(kv.kv_latent_uva_dev),
            d_batch_state_[r]->slot_in_uva,
            &d_batch_state_[r]->slot_vram_stride,
            kBatchUvaStride,
            &d_batch_state_[r]->slot_uva_stride);

        cuda_ops::launch_sm75_mla_decode_multiseq(
            sp.q_buf, w.w_knope_T_i8, w.w_knope_T_scales, w.w_v_i8, w.w_v_scales,
            static_cast<const half*>(kv.kv_latent_vram),
            w.learnable_sink, sp.q_lat, sp.c_out, sp.attn_out,
            B, H_loc, d_pos_B, d_slot_B, kv.slot_stride, is_swa, cfg_.sliding_window, attn_scale, stream,
            static_cast<const half*>(kv.kv_latent_uva_dev),
            d_batch_state_[r]->slot_in_uva,
            &d_batch_state_[r]->slot_vram_stride,
            kBatchUvaStride,
            &d_batch_state_[r]->slot_uva_stride,
            nullptr,
            w.linear_gate_i8, w.linear_gate_scales, sp.x_i8_MK, sp.x_sc_M, w.linear_gate_i8 ? D : 0);
        bmark(3);

        cuda_ops::launch_quant_fp16_to_i8_smallM(sp.attn_out, sp.x_i8_MK, sp.x_sc_M, B, H_loc * 256, stream);
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            w.o_proj_i8, w.o_proj_scales, sp.x_i8_MK, sp.x_sc_M, sp.branch_MD, nullptr,
            B, D, H_loc * 256, 0, false, stream);
        bmark(4);

        Tp4Communicator::L2PrefetchHints pf_attn{};
        if (w.is_moe) {
            pf_attn.ptr[0] = w.router_weight_fp16; pf_attn.bytes[0] = static_cast<size_t>(cfg_.n_routed_experts / 2) * D * sizeof(half);
            pf_attn.ptr[1] = w.routed_down_i8;     pf_attn.bytes[1] = static_cast<size_t>(cfg_.routed_expert_hidden_size / 2) * D;
        } else {
            pf_attn.ptr[0] = w.dense_gate_i8;      pf_attn.bytes[0] = 4ULL * 1024 * 1024;
        }
        Tp4Communicator::FusedRank2Uncensor unc_attn{};
        const Tp4Communicator::FusedRank2Uncensor* unc_attn_ptr = nullptr;
        if (uncensor_loaded_ && h_unc_scales_[l][0] != 0.0f) {
            const size_t uoff = static_cast<size_t>(l) * 2 * D;
            unc_attn.u_2D       = d_unc_u_attn_[r] + uoff;
            unc_attn.v_2D       = d_unc_v_attn_[r] + uoff;
            unc_attn.scale      = h_unc_scales_[l][0];
            unc_attn.d_enabled  = d_uncensor_enabled_[r];
            unc_attn.d_row_mask = d_batch_state_[r]->unc_row_mask;
            unc_attn_ptr        = &unc_attn;
        }
        comm_.allreduce_fp16_fused_rmsnorm_ihc(
            r, sp.branch_MD, sp.streams_M4D, sp.h_post_M4, w.post_proj_norm,
            B, D, cfg_.rms_norm_eps, stream, &pf_attn, unc_attn_ptr);
        bmark(5);

        if (!w.is_moe) {
            cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
                sp.streams_M4D, w.hc_mlp_fn_f16, w.hc_mlp_base, w.hc_mlp_scale,
                w.post_attention_layernorm, sp.h_post_M4, nullptr, sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
                B, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            const int32_t dense_loc = dense_inter_loc_;
            cuda_ops::launch_sm75_dp4a_gate_up_swiglu_smallM(
                w.dense_gate_i8, w.dense_gate_scales, w.dense_up_i8, w.dense_up_scales,
                sp.x_i8_MK, sp.x_sc_M, sp.mlp_mid, B, dense_loc, D, cfg_.swiglu_limit, stream);
            cuda_ops::launch_quant_fp16_to_i8_smallM(sp.mlp_mid, sp.x_i8_MK, sp.x_sc_M, B, dense_loc, stream);
            cuda_ops::launch_sm75_dp4a_gemm_smallM(
                w.dense_down_i8, w.dense_down_scales, sp.x_i8_MK, sp.x_sc_M, sp.branch_MD, nullptr,
                B, D, dense_loc, 0, false, stream);
            Tp4Communicator::L2PrefetchHints pf_mlp{};
            if (l + 1 < cfg_.num_hidden_layers) {
                const auto& nw = shards_[r][l + 1];
                pf_mlp.ptr[0] = nw.q_a_proj_i8;  pf_mlp.bytes[0] = 512ULL * D;
                pf_mlp.ptr[1] = nw.kv_a_proj_i8; pf_mlp.bytes[1] = 288ULL * D;
                pf_mlp.ptr[2] = nw.q_b_proj_i8;  pf_mlp.bytes[2] = 2ULL * 1024 * 1024;
            }
            comm_.allreduce_fp16_fused_rmsnorm_ihc(
                r, sp.branch_MD, sp.streams_M4D, sp.h_post_M4, w.post_fc2_norm,
                B, D, cfg_.rms_norm_eps, stream, &pf_mlp);
            bmark(6); bmark(7); bmark(8); bmark(9);
            bacc(9);
        } else {
            cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
                sp.streams_M4D, w.hc_mlp_fn_f16, w.hc_mlp_base, w.hc_mlp_scale,
                w.post_attention_layernorm, sp.h_post_M4, sp.normed_MD, sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
                B, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            const int32_t rtr_rows = pcie_only_ ? cfg_.n_routed_experts : (cfg_.n_routed_experts / 2);
            const int32_t rdn_rows = pcie_only_ ? cfg_.routed_expert_hidden_size : (cfg_.routed_expert_hidden_size / 2);
            const int32_t rup_rows = pcie_only_ ? D : (D / 2);
            cuda_ops::launch_sm75_dp4a_moe_pre_fused_smallM(
                w.router_weight_fp16, sp.normed_MD,
                w.routed_down_i8, w.routed_down_scales,
                w.shared_gate_i8, w.shared_gate_scales,
                w.shared_up_i8, w.shared_up_scales,
                sp.x_i8_MK, sp.x_sc_M, sp.router_logits, sp.latent_fp16, sp.mlp_mid,
                B, rtr_rows, rdn_rows, inter_local, D, cfg_.swiglu_limit, stream,
                pair_half * (cfg_.n_routed_experts / 2), cfg_.n_routed_experts,
                pair_half * (cfg_.routed_expert_hidden_size / 2), cfg_.routed_expert_hidden_size);
            if (B <= 3) {
                comm_.nvlink_allgather_fp32_fp16_router_topk(
                    r, sp.router_logits, cfg_.n_routed_experts / 2,
                    sp.latent_fp16, cfg_.routed_expert_hidden_size / 2,
                    w.router_bias, sp.topk_ids, sp.topk_weights,
                    B, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
            } else {
                comm_.nvlink_allgather_fp32_fp16(
                    r, sp.router_logits, cfg_.n_routed_experts / 2,
                    sp.latent_fp16, cfg_.routed_expert_hidden_size / 2, B, stream);
                cuda_ops::launch_batched_sigmoid_topk_router(
                    sp.router_logits, w.router_bias, sp.topk_ids, sp.topk_weights,
                    B, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
            }
            bmark(6);

            cuda_ops::launch_sm75_tp4_moe_verify_smallM(
                slab_base, bytes_per_shard, w.layer_slot_offset,
                sp.topk_ids, sp.topk_weights, sp.latent_fp16, sp.latent_fp32,
                sp.moe_ws, B, cfg_.num_experts_per_tok, cfg_.routed_expert_hidden_size,
                inter_local, cfg_.swiglu_limit, stream,
                w.expert_ptrs, w.expert_touched);
            bmark(7);

            // Fused NVLink Pair-Reduce + Hidden-Latency Dual Quant + Linear FFN Rank-2 Uncensor (-77 kernels!)
            int8_t* a_i8 = sp.x_i8_MK;
            int8_t* b_i8 = sp.x_i8_MK + static_cast<size_t>(B) * static_cast<size_t>((inter_local + 255) & ~255);
            float*  a_sc = sp.x_sc_M;
            float*  b_sc = sp.x_sc_M + static_cast<size_t>(B) * static_cast<size_t>(inter_local >> 7);
            const bool fast_sdn_unc = uncensor_loaded_ && d_unc_q_ffn_[r] &&
                                      (h_unc_scales_[l][1] != 0.0f) && (h_unc_scales_[l][2] == 0.0f);
            const bool slow_dual_unc = uncensor_loaded_ && !fast_sdn_unc &&
                                       (h_unc_scales_[l][1] != 0.0f || h_unc_scales_[l][2] != 0.0f);
            const size_t qoff = static_cast<size_t>(l) * 2 * static_cast<size_t>(inter_local);
            comm_.nvlink_pair_allreduce_dual_quant_unc_alpha(
                r, sp.mlp_mid, a_i8, a_sc, inter_local,
                sp.latent_fp32, b_i8, b_sc, cfg_.routed_expert_hidden_size, B,
                fast_sdn_unc ? (d_unc_q_ffn_[r] + qoff) : nullptr,
                fast_sdn_unc ? sp.unc_alpha_M2 : nullptr, stream);
            const size_t uoff = static_cast<size_t>(l) * 2 * D;
            cuda_ops::launch_sm75_dp4a_shared_routed_up_fused_smallM(
                w.shared_down_i8, w.shared_down_scales, a_i8, a_sc, inter_local,
                w.routed_up_i8, w.routed_up_scales, b_i8, b_sc, cfg_.routed_expert_hidden_size,
                sp.branch_MD, B, D, stream, pair_half * (D / 2), rup_rows,
                slow_dual_unc ? sp.rup_scratch_MD : nullptr,
                fast_sdn_unc ? sp.unc_alpha_M2 : nullptr,
                fast_sdn_unc ? (d_unc_u_ffn_[r] + uoff) : nullptr,
                fast_sdn_unc ? h_unc_scales_[l][1] : 0.0f,
                fast_sdn_unc ? d_uncensor_enabled_[r] : nullptr,
                fast_sdn_unc ? d_batch_state_[r]->unc_row_mask : nullptr);
            if (slow_dual_unc) {
                cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp32(
                    sp.branch_MD, sp.rup_scratch_MD,
                    d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                    h_unc_scales_[l][1], h_unc_scales_[l][2],
                    pair_half * (D / 2), rup_rows, B, D, d_uncensor_enabled_[r], stream,
                    d_batch_state_[r]->unc_row_mask);
            }
            bmark(8);

            Tp4Communicator::L2PrefetchHints pf_mlp{};
            if (l + 1 < cfg_.num_hidden_layers) {
                const auto& nw = shards_[r][l + 1];
                pf_mlp.ptr[0] = nw.q_a_proj_i8;  pf_mlp.bytes[0] = 512ULL * D;
                pf_mlp.ptr[1] = nw.kv_a_proj_i8; pf_mlp.bytes[1] = 288ULL * D;
                pf_mlp.ptr[2] = nw.q_b_proj_i8;  pf_mlp.bytes[2] = 2ULL * 1024 * 1024;
            } else {
                pf_mlp.ptr[0] = d_lm_head_i4_[r]; pf_mlp.bytes[0] = 4ULL * 1024 * 1024;
            }
            comm_.allreduce_fp16_fused_rmsnorm_ihc(
                r, sp.branch_MD, sp.streams_M4D, sp.h_post_M4, w.combine_output_norm,
                B, D, cfg_.rms_norm_eps, stream, &pf_mlp);
            bmark(9);
            bacc(9);
        }
    }

    if (!do_head) return;

    bmark(9);
    cuda_ops::launch_batched_hc_head_and_final_norm(
        sp.streams_M4D, d_hc_head_fn_[r], d_hc_head_base_[r], d_hc_head_scale_[r],
        d_final_norm_[r], sp.h_MD, sp.normed_MD, B, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
    cuda_ops::launch_sm75_headscreen_0ulp_smallM(
        d_lm_head_i4_[r], d_lm_head_i4_s_[r], d_lm_head_fp16_[r],
        sp.normed_MD, sp.local_logits, sp.moe_ws,
        B, vocab_cnt_[r], vocab_off_[r], D,
        d_pos_B, d_temp, d_seed, sp.d_max_val, sp.d_max_idx, stream,
        &d_batch_state_[r]->top64_val[r][0][0], &d_batch_state_[r]->top64_idx[r][0][0]);
    bmark(10);
    if (do_bprof) {
        cudaEventSynchronize(bev[10]);
        float hdt = 0.0f; cudaEventElapsedTime(&hdt, bev[9], bev[10]);
        bms[9] = hdt;
        double tot = 0.0; for (int i = 0; i < 10; ++i) tot += bms[i];
        static int s_bprof_cnt = 0;
        if ((s_bprof_cnt++ % 16) == 2) {
            std::printf("[HT_BPROF B=%d] TOT=%.2fms | iHC1=%.2f QaKVa=%.2f QbMLA=%.2f GateO=%.2f AR1=%.2f PreMoE=%.2f MoE=%.2f PairRUP=%.2f AR2=%.2f Head=%.2f\n",
                        B, tot, bms[0], bms[1], bms[2], bms[3], bms[4], bms[5], bms[6], bms[7], bms[8], bms[9]);
            std::fflush(stdout);
        }
        for (int i = 0; i < 12; ++i) cudaEventDestroy(bev[i]);
    }

    cudaMemcpyAsync(h_spec_max_val_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_val,
                    static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_spec_max_idx_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_idx,
                    static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
}

void Hy41Tp4Runner::evict_batch_graphs(int32_t keep_max) {
    while (static_cast<int32_t>(batch_graph_lru_.size()) > keep_max) {
        int32_t old_b = batch_graph_lru_.front();
        batch_graph_lru_.erase(batch_graph_lru_.begin());
        if (old_b >= 1 && old_b <= 32 && batch_graphs_captured_[old_b]) {
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                if (batch_graph_execs_[old_b][r])   { cudaGraphExecDestroy(batch_graph_execs_[old_b][r]);   batch_graph_execs_[old_b][r] = nullptr; }
                if (batch_graphs_[old_b][r])        { cudaGraphDestroy(batch_graphs_[old_b][r]);            batch_graphs_[old_b][r] = nullptr; }
                if (batch_graph_execs_b_[old_b][r]) { cudaGraphExecDestroy(batch_graph_execs_b_[old_b][r]); batch_graph_execs_b_[old_b][r] = nullptr; }
                if (batch_graphs_b_[old_b][r])      { cudaGraphDestroy(batch_graphs_b_[old_b][r]);          batch_graphs_b_[old_b][r] = nullptr; }
            }
            batch_graphs_captured_[old_b] = false;
        }
    }
    // On full eviction (keep_max == 0, e.g. before UVA grow/trim/reclaim), ALWAYS invalidate DFly batch graphs too:
    // record_dfly_batch_k1_on_rank captures target_kv.kv_latent_uva_dev, so stale graphs would cause CUDA/HIP 700!
    if (keep_max <= 0) {
        for (int b = 1; b <= 16; ++b) {
            if (!dfly_batch_graphs_captured_[b]) continue;
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                if (dfly_batch_graph_execs_[b][r]) { cudaGraphExecDestroy(dfly_batch_graph_execs_[b][r]); dfly_batch_graph_execs_[b][r] = nullptr; }
                if (dfly_batch_graphs_[b][r])      { cudaGraphDestroy(dfly_batch_graphs_[b][r]);          dfly_batch_graphs_[b][r] = nullptr; }
            }
            dfly_batch_graphs_captured_[b] = false;
        }
    }
}

Status Hy41Tp4Runner::capture_batch_graphs(int32_t B) {
    if (B < 1 || B > 32) return Status::Error("Invalid batch B");
    if (batch_graphs_captured_[B]) return Status::OK();
    // Keep up to 8 batch graphs resident (~4-6 MiB/GPU each) to eliminate B=16..1 drain re-capture thrash,
    // while ALWAYS reclaiming idle verify/prefill scratch if GPU 0 headroom dips below 180 MiB!
    evict_batch_graphs(7);
    {
        size_t free_b = 0, tot_b = 0;
        cudaSetDevice(0);
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < (180ULL * 1024 * 1024)) {
            evict_verify_graphs(0);
            cudaMemGetInfo(&free_b, &tot_b);
            if (free_b < (180ULL * 1024 * 1024) && pf_allocated_) {
                for (int rr = 0; rr < num_ranks_; ++rr) pf_[rr].free_all(rr);
                pf_allocated_ = false;
            }
        }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamSynchronize(streams_[r]);
    }
    auto cleanup_b = [&](int max_r) {
        for (int j = 0; j <= max_r; ++j) {
            cudaSetDevice(j);
            if (batch_graph_execs_[B][j])   { cudaGraphExecDestroy(batch_graph_execs_[B][j]);   batch_graph_execs_[B][j] = nullptr; }
            if (batch_graphs_[B][j])        { cudaGraphDestroy(batch_graphs_[B][j]);            batch_graphs_[B][j] = nullptr; }
            if (batch_graph_execs_b_[B][j]) { cudaGraphExecDestroy(batch_graph_execs_b_[B][j]); batch_graph_execs_b_[B][j] = nullptr; }
            if (batch_graphs_b_[B][j])      { cudaGraphDestroy(batch_graphs_b_[B][j]);          batch_graphs_b_[B][j] = nullptr; }
        }
    };
    const int32_t split_l = std::min<int32_t>(kEngramSegSplitLayer, cfg_.num_hidden_layers);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        // Segment A: Embed + Layers 0..10 (reads ONLY Engram ei=0 at Layer 1!)
        cudaError_t err = cudaStreamBeginCapture(streams_[r], cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) { cleanup_b(r); return Status::Error(cudaGetErrorString(err)); }
        record_batch_step_on_rank(r, B, 0, split_l, true, false);
        err = cudaStreamEndCapture(streams_[r], &batch_graphs_[B][r]);
        if (err != cudaSuccess) { cleanup_b(r); return Status::Error(cudaGetErrorString(err)); }
        err = cudaGraphInstantiate(&batch_graph_execs_[B][r], batch_graphs_[B][r], nullptr, nullptr, 0);
        if (err != cudaSuccess) { cleanup_b(r); return Status::Error(cudaGetErrorString(err)); }

        // Segment B: Layers 11..41 + Head (reads Engram ei=1..3 computed concurrently on Xeon during SegA!)
        err = cudaStreamBeginCapture(streams_[r], cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) { cleanup_b(r); return Status::Error(cudaGetErrorString(err)); }
        record_batch_step_on_rank(r, B, split_l, cfg_.num_hidden_layers, false, true);
        err = cudaStreamEndCapture(streams_[r], &batch_graphs_b_[B][r]);
        if (err != cudaSuccess) { cleanup_b(r); return Status::Error(cudaGetErrorString(err)); }
        err = cudaGraphInstantiate(&batch_graph_execs_b_[B][r], batch_graphs_b_[B][r], nullptr, nullptr, 0);
        if (err != cudaSuccess) { cleanup_b(r); return Status::Error(cudaGetErrorString(err)); }
    }
    batch_graphs_captured_[B] = true;
    batch_graph_lru_.push_back(B);
    return Status::OK();
}


void Hy41Tp4Runner::migrate_slot_vram_to_uva(int32_t slot, int32_t cur_len, int32_t vram_stride,
                                             int32_t uva_stride) {
    if (slot < 0 || slot >= 16 || cur_len <= 0) return;
    const int32_t eff_uva = (uva_stride > 0) ? uva_stride : kBatchUvaStride;
    const size_t copy_bytes = static_cast<size_t>(cur_len) * 576 * sizeof(half);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& kv = kv_caches_[r]->layer(l);
            if (kv.type == LayerAttnType::SLIDING_SWA || !kv.kv_latent_uva_host) continue;
            const half* src = static_cast<const half*>(kv.kv_latent_vram)
                            + static_cast<size_t>(slot) * static_cast<size_t>(vram_stride) * 576;
            half* dst = static_cast<half*>(kv.kv_latent_uva_host)
                      + static_cast<size_t>(slot) * static_cast<size_t>(eff_uva) * 576;
            cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyDeviceToHost, streams_[r]);
        }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "migrate_slot_vram_to_uva", r);
    }
}

void Hy41Tp4Runner::step_batch_tp4(int32_t B, const int32_t* tok_ids, const int32_t* pos_B, const int32_t* slot_B,
                                   float temperature, uint64_t seed, int32_t* out_next_toks,
                                   const uint8_t* unc_row_mask_opt,
                                   const SamplingParams* const* sps_opt,
                                   const std::vector<int32_t>* const* hists_opt,
                                   const uint8_t* slot_in_uva_opt,
                                   int32_t vram_stride_override,
                                   int32_t uva_stride_override) {
    const uint8_t def_unc = (uncensor_loaded_ && uncensor_default_.load()) ? 1 : 0;
    h_batch_state_->slot_vram_stride = (vram_stride_override > 0) ? vram_stride_override : kBatchVramStride;
    h_batch_state_->slot_uva_stride  = (uva_stride_override > 0)  ? uva_stride_override  : kBatchUvaStride;
    for (int b = 0; b < B; ++b) {
        h_batch_state_->tok_ids[b]      = tok_ids[b];
        h_batch_state_->pos[b]          = pos_B[b];
        h_batch_state_->slot[b]         = slot_B[b];
        h_batch_state_->unc_row_mask[b] = unc_row_mask_opt ? unc_row_mask_opt[b] : def_unc;
        h_batch_state_->slot_in_uva[b]  = slot_in_uva_opt ? slot_in_uva_opt[b] : 0;
    }
    const bool use_per_slot_top256 = (sps_opt != nullptr);
    h_batch_state_->temperature = use_per_slot_top256 ? 0.0f : temperature;
    h_batch_state_->seed        = seed;

    static const bool force_eager_bprof = (std::getenv("HT_BATCH_PROF") != nullptr);
    // Transient-tail guard: capture steady-state B=8/16 on step 2 (saves 2 eager steps on C8/C16 bursts!),
    // while requiring >= 4 occurrences for drain tails (B=7/6/5/3/etc.) to avoid wasting ~90ms on 1-step tails!
    ++batch_seen_cnt_[B];
    const int32_t cap_min = (B == 1 || B == 2 || B == 4 || B == 8 || B == 16) ? 2 : 4;
    if (!force_eager_bprof && !batch_graphs_captured_[B] && batch_seen_cnt_[B] >= cap_min) {
        auto st = capture_batch_graphs(B);
        if (!st) std::fprintf(stderr, "[HuaTeng] Batch graph capture B=%d warn: %s\n", B, st.message.c_str());
    }
    wait_aux_lru_on_compute();
    if (!force_eager_bprof && batch_graphs_captured_[B]) {
        // 2-Segment Async CPU-Engram Overlap (100% race-free via CUDA stream order, hides 75% CPU Engram!):
        //   1. Compute ONLY ei=0 (Layer 1) before launching SegA (Layers 0..10).
        //   2. Compute ei=1..3 (Layers 11,21,31) on 16 Xeon cores WHILE GPU executes Layers 0..10 (~5-7.5ms)!
        //   3. Enqueue SegB (Layers 11..41 + Head) onto same stream -> 0 GPU bubble, -3 to -4.5 ms/step!
        prepare_engram_batch(B, tok_ids, pos_B, hists_opt, slot_B, 0, 1);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(batch_graph_execs_[B][r], streams_[r]), "batch_graph_a_launch", r);
        }
        prepare_engram_batch(B, tok_ids, pos_B, hists_opt, slot_B, 1, 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(batch_graph_execs_b_[B][r], streams_[r]), "batch_graph_b_launch", r);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "batch_graph_sync", r);
        }
    } else {
        prepare_engram_batch(B, tok_ids, pos_B, hists_opt, slot_B, 0, 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        std::vector<std::thread> ths;
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                record_batch_step_on_rank(r, B);
                check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "batch_eager_sync", r);
            });
        }
        for (auto& th : ths) th.join();
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    promote_hot_experts_lru(2, false, false);

    if (use_per_slot_top256) {
        static const std::vector<int32_t> kEmptyHist;
        std::pair<float, int32_t> cands[256];
        for (int b = 0; b < B; ++b) {
            const auto& bsp = *sps_opt[b];
            const auto& hist = (hists_opt && hists_opt[b]) ? *hists_opt[b] : kEmptyHist;
            if (bsp.greedy || bsp.temperature <= 0.01f) {
                float best_v = -1e30f;
                int32_t best_i = 0;
                for (int r = 0; r < num_ranks_; ++r) {
                    float v = h_spec_max_val_[r * cuda_ops::HT_SPEC_MAX_M + b];
                    if (v > best_v) { best_v = v; best_i = h_spec_max_idx_[r * cuda_ops::HT_SPEC_MAX_M + b]; }
                }
                const int32_t* hptr = hist.empty() ? nullptr : hist.data();
                if (TokenSampler::is_suppressed_special_token(best_i, bsp.suppress_tool_tags, bsp.enable_thinking, hptr, hist.size())) {
                    const bool is_tool_tok = TokenSampler::is_native_tool_token(best_i) ||
                                             TokenSampler::is_drifted_tool_drift_token(best_i, hptr, hist.size());
                    if (bsp.suppress_tool_tags && is_tool_tok && bsp.suppressed_tool_hit) *bsp.suppressed_tool_hit = true;
                    const bool avoid_eos = (bsp.suppress_tool_tags && is_tool_tok);
                    float fb_v = -1e30f;
                    int32_t fb_i = best_i;
                    for (int r = 0; r < num_ranks_; ++r) {
                        for (int j = 0; j < 64; ++j) {
                            const int32_t tid = h_batch_state_->top64_idx[r][b][j];
                            const float val = h_batch_state_->top64_val[r][b][j];
                            if (tid >= 0 && std::isfinite(val) && val > fb_v &&
                                !(avoid_eos && tid == cfg_.eos_token_id) &&
                                !TokenSampler::is_suppressed_special_token(tid, bsp.suppress_tool_tags, bsp.enable_thinking, hptr, hist.size())) {
                                fb_v = val;
                                fb_i = tid;
                            }
                        }
                    }
                    best_i = fb_i;
                }
                out_next_toks[b] = best_i;
            } else {
                int n_c = 0;
                for (int r = 0; r < num_ranks_; ++r) {
                    for (int j = 0; j < 64; ++j) {
                        cands[n_c++] = {h_batch_state_->top64_val[r][b][j], h_batch_state_->top64_idx[r][b][j]};
                    }
                }
                out_next_toks[b] = TokenSampler::sample_top256_coupled_gumbel(cands, n_c, hist, bsp, pos_B[b]);
            }
        }
        return;
    }

    for (int b = 0; b < B; ++b) {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int r = 0; r < num_ranks_; ++r) {
            float v = h_spec_max_val_[r * cuda_ops::HT_SPEC_MAX_M + b];
            if (v > best_v) { best_v = v; best_i = h_spec_max_idx_[r * cuda_ops::HT_SPEC_MAX_M + b]; }
        }
        if (hists_opt && hists_opt[b]) {
            const auto& hist = *hists_opt[b];
            const bool st = (sps_opt && sps_opt[b]) ? sps_opt[b]->suppress_tool_tags : false;
            const bool et = (sps_opt && sps_opt[b]) ? sps_opt[b]->enable_thinking : true;
            if (TokenSampler::is_suppressed_special_token(best_i, st, et, hist.data(), hist.size())) {
                const bool avoid_eos = (st && TokenSampler::is_native_tool_token(best_i));
                float fb_v = -1e30f;
                int32_t fb_i = best_i;
                for (int r = 0; r < num_ranks_; ++r) {
                    for (int j = 0; j < 64; ++j) {
                        const int32_t tid = h_batch_state_->top64_idx[r][b][j];
                        const float val = h_batch_state_->top64_val[r][b][j];
                        if (tid >= 0 && std::isfinite(val) && val > fb_v &&
                            !(avoid_eos && tid == cfg_.eos_token_id) &&
                            !TokenSampler::is_suppressed_special_token(tid, st, et, hist.data(), hist.size())) {
                            fb_v = val;
                            fb_i = tid;
                        }
                    }
                }
                best_i = fb_i;
            }
        }
        out_next_toks[b] = best_i;
    }
}


Status Hy41Tp4Runner::generate_batch(const std::vector<std::string>& prompts,
                                     const SamplingParams& sp,
                                     const AdapterManager& adapters,
                                     const AdapterSelection& active_adapters,
                                     std::vector<std::string>& out_replies,
                                     double* out_agg_tok_per_sec,
                                     int32_t uncensor_override) {
    const size_t n = prompts.size();
    std::vector<SamplingParams> sps(n, sp);
    std::vector<uint8_t> unc_flags(n, resolve_uncensor(uncensor_override) ? 1 : 0);
    return generate_batch_hetero(prompts, sps, unc_flags, adapters, active_adapters, out_replies, out_agg_tok_per_sec);
}

Status Hy41Tp4Runner::generate_batch_hetero(const std::vector<std::string>& prompts,
                                            const std::vector<SamplingParams>& sps,
                                            const std::vector<uint8_t>& unc_flags,
                                            const AdapterManager& adapters,
                                            const AdapterSelection& active_adapters,
                                            std::vector<std::string>& out_replies,
                                            double* out_agg_tok_per_sec) {
    if (!loaded_) return Status::Error("Hy41Tp4Runner not loaded");
    const int32_t B_tot = static_cast<int32_t>(prompts.size());
    if (B_tot <= 0) return Status::OK();
    if (B_tot == 1 || !active_adapters.empty()) {
        out_replies.resize(B_tot);
        double tps_sum = 0.0;
        for (int i = 0; i < B_tot; ++i) {
            double t = 0.0;
            auto st = generate(prompts[i], sps[i], adapters, active_adapters, out_replies[i], &t,
                               true, false, true, unc_flags[i] ? 1 : 0);
            if (!st) return st;
            tps_sum += t;
        }
        if (out_agg_tok_per_sec) *out_agg_tok_per_sec = tps_sum / B_tot;
        return Status::OK();
    }

    cached_prefix_tokens_.clear();
    cached_kv_end_pos_ = 0;
    invalidate_mm_prefix_cache();
    invalidate_l1_uva_cache();
    use_uva_kv_ = false;
    out_replies.assign(B_tot, "");
    size_t total_gen_tokens = 0;
    auto t_dec_start = std::chrono::steady_clock::now();
    bool started_dec = false;

    const int32_t kv_cap = kv_caches_[0] ? std::clamp<int32_t>(kv_caches_[0]->layer(0).max_slots, 4, 16) : 16;
    for (int32_t base = 0; base < B_tot; base += kv_cap) {
        const int32_t B = std::min(kv_cap, B_tot - base);
        std::vector<std::vector<int32_t>> gen(B);
        std::vector<std::vector<int32_t>> hist(B);
        std::vector<int32_t> cur_tok(B, cfg_.eos_token_id);
        std::vector<int32_t> cur_pos(B, 0);
        std::vector<int32_t> cur_slot(B, 0);
        std::vector<bool>    finished(B, false);

        std::vector<std::vector<int32_t>> prompt_toks(B);
        std::vector<uint8_t> slot_uva(B, 0);
        std::vector<int32_t> pf_off(B, 0);
        std::vector<bool>    pf_done(B, false);
        int32_t num_pf_done = 0;
        int32_t sum_prompt_toks = 0;
        int32_t max_steps_batch = 1;
        bool all_nonempty = true;
        bool uniform_unc = true;
        bool all_greedy = true;
        const uint8_t first_unc = unc_flags[base];
        for (int b = 0; b < B; ++b) {
            if (unc_flags[base + b] != first_unc) uniform_unc = false;
            if (!sps[base + b].greedy && sps[base + b].temperature > 0.01f) all_greedy = false;
            if (sps[base + b].max_new_tokens > max_steps_batch) max_steps_batch = sps[base + b].max_new_tokens;
            prompt_toks[b] = tokenizer_.encode(prompts[base + b], false);
            hist[b] = prompt_toks[b];
            cur_slot[b] = b;
            // Slots 0..7 start in GDDR6 VRAM (1024 tok/slot) when prompt fits; slots 8..15 or >1023 use NUMA UVA (4096 tok/slot).
            slot_uva[b] = (b >= 8 || static_cast<int32_t>(prompt_toks[b].size()) >= kBatchVramStride) ? 1 : 0;
            if (prompt_toks[b].empty()) {
                finished[b] = true;
                pf_done[b] = true;
                all_nonempty = false;
                ++num_pf_done;
            } else {
                sum_prompt_toks += static_cast<int32_t>(prompt_toks[b].size());
            }
        }

        // Grouped Base/Uncensored + Mixed-Temperature Pack-4K Fast Prefill!
        if (all_nonempty && B >= 2) {
            for (int u = 0; u <= 1; ++u) {
                std::vector<int32_t> g_slots;
                std::vector<std::vector<int32_t>> g_seqs;
                std::vector<uint8_t> g_uva;
                std::vector<const SamplingParams*> g_sps;
                std::vector<const std::vector<int32_t>*> g_hists;
                int32_t g_sum = 0;
                auto flush_group = [&]() {
                    if (g_slots.size() >= 2) {
                        set_uncensor_runtime_flag(u != 0);
                        std::vector<int32_t> first_toks;
                        if (prefill_packed_slots(g_seqs, g_slots, first_toks, &g_uva,
                                                 kBatchVramStride, kBatchUvaStride, &g_sps, &g_hists)) {
                            for (size_t i = 0; i < g_slots.size(); ++i) {
                                int32_t bi = g_slots[i];
                                cur_tok[bi] = first_toks[i];
                                cur_pos[bi] = static_cast<int32_t>(prompt_toks[bi].size());
                                pf_done[bi] = true;
                                ++num_pf_done;
                            }
                        }
                    }
                    g_slots.clear(); g_seqs.clear(); g_uva.clear(); g_sps.clear(); g_hists.clear(); g_sum = 0;
                };
                for (int b = 0; b < B; ++b) {
                    if (pf_done[b] || unc_flags[base + b] != static_cast<uint8_t>(u)) continue;
                    const int32_t plen = static_cast<int32_t>(prompt_toks[b].size());
                    if (plen > 4096) continue;
                    if (!g_slots.empty() && g_sum + plen > 4096) flush_group();
                    g_slots.push_back(b);
                    g_seqs.push_back(prompt_toks[b]);
                    g_uva.push_back(slot_uva[b]);
                    g_sps.push_back(&sps[base + b]);
                    g_hists.push_back(&hist[b]);
                    g_sum += plen;
                }
                flush_group();
            }
        }
        (void)uniform_unc;
        (void)all_greedy;
        (void)first_unc;
        (void)sum_prompt_toks;

        constexpr int32_t kInterleaveChunk = 2048;
        while (num_pf_done < B) {
            for (int b = 0; b < B; ++b) {
                if (pf_done[b]) continue;
                set_uncensor_runtime_flag(unc_flags[base + b] != 0);
                int32_t rem = static_cast<int32_t>(prompt_toks[b].size()) - pf_off[b];
                int32_t take = std::min(kInterleaveChunk, rem);
                bool is_last = (pf_off[b] + take == static_cast<int32_t>(prompt_toks[b].size()));
                std::vector<int32_t> slice(prompt_toks[b].begin() + pf_off[b],
                                           prompt_toks[b].begin() + pf_off[b] + take);
                std::vector<float> tmp_logits;
                const bool want_sample = is_last && !sps[base + b].greedy && sps[base + b].temperature > 0.01f;
                if (want_sample) tmp_logits.resize(cfg_.vocab_size);
                const bool use_uva_b = (slot_uva[b] != 0);
                int32_t tok = prefill_tokens_batched(
                    slice, pf_off[b], !want_sample, want_sample ? &tmp_logits : nullptr, b,
                    use_uva_b, use_uva_b ? kBatchUvaStride : kBatchVramStride, is_last);
                if (want_sample) {
                    std::vector<int32_t> idx(tmp_logits.size());
                    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int32_t>(i);
                    const size_t k256 = std::min<size_t>(256, idx.size());
                    std::partial_sort(idx.begin(), idx.begin() + k256, idx.end(),
                                      [&](int32_t x, int32_t y) { return tmp_logits[x] > tmp_logits[y]; });
                    std::pair<float, int32_t> cands[256];
                    for (size_t i = 0; i < k256; ++i) cands[i] = {tmp_logits[idx[i]], idx[i]};
                    tok = TokenSampler::sample_top256_coupled_gumbel(
                        cands, static_cast<int32_t>(k256), hist[b], sps[base + b],
                        static_cast<int32_t>(prompt_toks[b].size()) - 1);
                }
                pf_off[b] += take;
                if (is_last) {
                    cur_tok[b] = tok;
                    cur_pos[b] = static_cast<int32_t>(prompt_toks[b].size());
                    pf_done[b] = true;
                    ++num_pf_done;
                }
            }
        }

        if (!started_dec) {
            t_dec_start = std::chrono::steady_clock::now();
            started_dec = true;
        }

        // Heterogeneous Static CUDA Graph Decode + Online-Gated Batched Spec (activates on C=2..4 when acc >= 62%,
        // or forced via HUATENG_BATCH_SPEC=1; avoids prose MoE verify overhead when acc < break-even!).
        const char* bspec_env = std::getenv("HUATENG_BATCH_SPEC");
        const bool enable_batch_spec = dfly_[0].loaded && spec_[0].batch_anchor_h && (bspec_env && std::atoi(bspec_env) != 0);
        size_t batch_spec_steps = 0, batch_spec_accepted = 0, batch_spec_drafted = 0;

        for (int32_t step = 0; step < max_steps_batch; ++step) {
            int32_t active_idx[16];
            int32_t toks_in[16], pos_in[16], slot_in[16], toks_out[16];
            uint8_t unc_in[16], uva_in[16];
            const SamplingParams* sp_ptrs[16];
            const std::vector<int32_t>* hist_ptrs[16];
            int32_t active_B = 0;
            for (int b = 0; b < B; ++b) {
                if (finished[b]) continue;
                const auto& bsp = sps[base + b];
                if (cur_tok[b] == cfg_.eos_token_id ||
                    static_cast<int32_t>(gen[b].size()) >= bsp.max_new_tokens ||
                    cur_pos[b] >= kBatchUvaStride - 1) {
                    finished[b] = true;
                    continue;
                }
                gen[b].push_back(cur_tok[b]);
                hist[b].push_back(cur_tok[b]);
                ++total_gen_tokens;
                if (bsp.loop_guard && !bsp.enable_thinking && detect_repetition_loop(gen[b], false, 0, &tokenizer_)) {
                    finished[b] = true;
                    continue;
                }
                if (static_cast<int32_t>(gen[b].size()) < bsp.max_new_tokens) {
                    // Seamless live VRAM -> UVA migration (leave 2-slot safety margin for K=1 batch spec!)
                    if (!slot_uva[b] && cur_pos[b] + 2 >= kBatchVramStride) {
                        migrate_slot_vram_to_uva(cur_slot[b], cur_pos[b], kBatchVramStride);
                        slot_uva[b] = 1;
                    }
                    active_idx[active_B] = b;
                    toks_in[active_B]    = cur_tok[b];
                    pos_in[active_B]     = cur_pos[b]++;
                    slot_in[active_B]    = cur_slot[b];
                    unc_in[active_B]     = unc_flags[base + b];
                    uva_in[active_B]     = slot_uva[b];
                    sp_ptrs[active_B]    = &bsp;
                    hist_ptrs[active_B]  = &hist[b];
                    ++active_B;
                }
            }
            if (active_B == 0) break;

            bool can_spec = enable_batch_spec && active_B >= 2 && active_B <= 8;
            if (can_spec) {
                for (int a = 0; a < active_B; ++a) {
                    if (pos_in[a] + 2 >= kBatchUvaStride) { can_spec = false; break; }
                }
            }
            if (can_spec) {
                int32_t draft_toks[8];
                propose_dfly_batch_k1_tp4(active_B, toks_in, pos_in, slot_in, uva_in,
                                          kBatchVramStride, kBatchUvaStride, draft_toks, unc_in);
                int32_t p_toks[16], p_pos[16], p_slot[16], p_out[16];
                uint8_t p_unc[16], p_uva[16];
                const SamplingParams* p_sps[16];
                const std::vector<int32_t>* p_hists[16];
                std::vector<int32_t> draft_hists[8];
                for (int a = 0; a < active_B; ++a) {
                    p_toks[2 * a]     = toks_in[a];
                    p_pos[2 * a]      = pos_in[a];
                    p_slot[2 * a]     = slot_in[a];
                    p_unc[2 * a]      = unc_in[a];
                    p_uva[2 * a]      = uva_in[a];
                    p_sps[2 * a]      = sp_ptrs[a];
                    p_hists[2 * a]    = hist_ptrs[a];

                    p_toks[2 * a + 1] = draft_toks[a];
                    p_pos[2 * a + 1]  = pos_in[a] + 1;
                    p_slot[2 * a + 1] = slot_in[a];
                    p_unc[2 * a + 1]  = unc_in[a];
                    p_uva[2 * a + 1]  = uva_in[a];
                    p_sps[2 * a + 1]  = sp_ptrs[a];
                    if (!sp_ptrs[a]->greedy && sp_ptrs[a]->temperature > 0.01f) {
                        draft_hists[a] = *hist_ptrs[a];
                        draft_hists[a].push_back(draft_toks[a]);
                        p_hists[2 * a + 1] = &draft_hists[a];
                    } else {
                        p_hists[2 * a + 1] = hist_ptrs[a];
                    }
                }
                step_batch_tp4(2 * active_B, p_toks, p_pos, p_slot, 0.0f, 0, p_out,
                               p_unc, p_sps, p_hists, p_uva);

                int32_t win_rows[8];
                ++batch_spec_steps;
                batch_spec_drafted += static_cast<size_t>(active_B);
                for (int a = 0; a < active_B; ++a) {
                    const int32_t b  = active_idx[a];
                    const int32_t t0 = p_out[2 * a];
                    const int32_t t1 = p_out[2 * a + 1];
                    const auto& bsp  = sps[base + b];
                    if (t0 == draft_toks[a] && draft_toks[a] != cfg_.eos_token_id &&
                        static_cast<int32_t>(gen[b].size()) < bsp.max_new_tokens &&
                        cur_pos[b] < kBatchUvaStride - 1) {
                        gen[b].push_back(draft_toks[a]);
                        hist[b].push_back(draft_toks[a]);
                        ++total_gen_tokens;
                        ++batch_spec_accepted;
                        ++cur_pos[b];
                        if (bsp.loop_guard && !bsp.enable_thinking && detect_repetition_loop(gen[b], false, 0, &tokenizer_)) {
                            finished[b] = true;
                        }
                        cur_tok[b]  = t1;
                        win_rows[a] = 2 * a + 1;
                    } else {
                        cur_tok[b]  = t0;
                        win_rows[a] = 2 * a;
                    }
                }
                commit_batch_anchor_h_tp4(active_B, win_rows, slot_in);
            } else {
                step_batch_tp4(active_B, toks_in, pos_in, slot_in, 0.0f, 0, toks_out,
                               unc_in, sp_ptrs, hist_ptrs, uva_in);
                int32_t win_rows[16];
                for (int a = 0; a < active_B; ++a) {
                    cur_tok[active_idx[a]] = toks_out[a];
                    win_rows[a] = a;
                }
                if (enable_batch_spec) commit_batch_anchor_h_tp4(active_B, win_rows, slot_in);
            }
        }
        if (batch_spec_steps > 0) {
            double acc_pct = 100.0 * static_cast<double>(batch_spec_accepted) / std::max<size_t>(batch_spec_drafted, 1);
            std::printf("[HuaTeng Batch Spec C=%d] steps=%zu accepted=%zu/%zu (%.1f%% -> %.2f tok/user/step)\n",
                        B, batch_spec_steps, batch_spec_accepted, batch_spec_drafted, acc_pct,
                        1.0 + acc_pct / 100.0);
        }

        for (int b = 0; b < B; ++b) {
            out_replies[base + b] = tokenizer_.decode(gen[b]);
        }
    }

    auto t_dec_end = std::chrono::steady_clock::now();
    double dec_sec = std::chrono::duration<double>(t_dec_end - t_dec_start).count();
    double agg_tps = static_cast<double>(total_gen_tokens) / std::max(dec_sec, 1e-6);
    if (out_agg_tok_per_sec) *out_agg_tok_per_sec = agg_tps;
    std::printf("[HuaTeng Hetero Batch C=%d] Decoded %zu total tok in %.1f ms (%.1f agg tok/s | %.1f tok/s/user)\n",
                B_tot, total_gen_tokens, dec_sec * 1000.0, agg_tps, agg_tps / B_tot);
    return Status::OK();
}

// =============================================================================
// Step-Level Continuous Batching Scheduler (C = 1..16)
//   - Pure Solo (active == 0 && pending == 1): full DFly2.1 + SpecMem + 64K UVA + live SSE!
//   - Concurrent (active > 0 || pending >= 2): dynamic 16-slot join/leave with zero batch-boundary stalls,
//     Dual-Tier Exact FP16 KV (1024 VRAM / 4096 UVA), 512-token Chunked Prefill Interleaving,
//     short-prompt priority with 8 s starvation guard, and instant client-disconnect slot release.
// =============================================================================
void Hy41Tp4Runner::run_continuous_scheduler() {
    struct ContinuousSlot {
        bool active = false;
        int32_t slot_id = 0;
        bool in_uva = false;
        std::shared_ptr<PendingHttpReq> req;
        SamplingParams eff_sp;
        std::vector<int32_t> prompt_ids;
        int32_t cached_tokens = 0;
        int32_t pf_off = 0;
        bool pf_done = false;
        std::vector<int32_t> gen;
        std::vector<int32_t> hist;
        int32_t cur_tok = 0;
        int32_t cur_pos = 0;
        uint8_t unc_flag = 0;
        bool in_thinking = false;
        bool inject_think_end_next = false;
        bool thinking_forced_closed = false;
        bool thinking_loop_broken = false;
        int32_t think_toks = 0;
        int32_t think_budget = 0;
        size_t  phase_tok_start = 0;
        std::string stop_tail;
        size_t max_stop_len = 0;
        std::chrono::steady_clock::time_point t_dec_start;
        bool dec_started = false;
        bool anchor_h_ready = false;
        // Per-slot 100% isolated SpecMem (0 cross-tenant bleed, 0ms CPU N-gram copy drafts!)
        std::unique_ptr<SpecMemDrafter> spec_mem;
    };

    std::array<ContinuousSlot, 16> slots{};
    for (int i = 0; i < 16; ++i) slots[i].slot_id = i;
    auto should_close_think_slot = [&](const ContinuousSlot& sref, int32_t last_tok) -> bool {
        if (sref.think_toks < sref.think_budget) return false;
        const int32_t grace = std::min<int32_t>(48, std::max<int32_t>(16, sref.think_budget / 6));
        if (sref.think_toks >= sref.think_budget + grace || sref.eff_sp.max_new_tokens - sref.think_toks <= 32) {
            return true;
        }
        const std::string piece = tokenizer_.decode_token(last_tok);
        if (piece.empty()) return false;
        const char ch = piece.back();
        if (ch == '\n' || ch == '.' || ch == '!' || ch == '?' || ch == ';') return true;
        return (piece.find("\xe3\x80\x82") != std::string::npos ||
                piece.find("\xef\xbc\x81") != std::string::npos ||
                piece.find("\xef\xbc\x9f") != std::string::npos);
    };
    int32_t active_count = 0;
    // Collision-free Dual-Tier SSD-FTL Layout (switched ONLY when active_count == 0):
    //   - VRAM stride: 1024 tok/slot (8 slots) for C <= 8, or 512 tok/slot (16 slots) for C = 9..16 bursts
    //   - UVA stride : 4096 tok/slot (16 slots = 64K) default, OR 8192 tok/slot (8 slots = 64K, 0 extra RAM!)
    //                  when a C <= 8 long-context (4K..8K) burst arrives!
    int32_t cur_vram_stride = kBatchVramStride;
    int32_t max_vram_slots  = 8;
    int32_t cur_uva_stride  = kBatchUvaStride;
    int32_t max_batch_slots = 16;

    auto finish_slot = [&](ContinuousSlot& sl, Status st, bool hit_eos, bool hit_len, bool hit_loop) {
        double tps = 0.0;
        if (sl.dec_started && !sl.gen.empty()) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - sl.t_dec_start).count();
            tps = static_cast<double>(sl.gen.size()) / std::max(sec, 1e-6);
        }
        GenerateOutcome oc;
        oc.prompt_tokens = static_cast<int32_t>(sl.prompt_ids.size());
        oc.cached_tokens = sl.cached_tokens;
        oc.completion_tokens = static_cast<int32_t>(sl.gen.size());
        oc.reasoning_tokens = sl.think_toks;
        oc.hit_eos = hit_eos;
        oc.hit_length = hit_len;
        oc.hit_loop = hit_loop;
        oc.thinking_forced_closed = sl.thinking_forced_closed;
        oc.thinking_loop_broken = sl.thinking_loop_broken;
        std::string txt = st ? tokenizer_.decode(sl.gen) : std::string{};
        sl.req->prom.set_value({st, std::move(txt), tps, oc});
        sl = ContinuousSlot{};
        sl.active = false;
        --active_count;
        active_slots_telemetry_.store(active_count);
    };

    auto is_batch_eligible = [&](const PendingHttpReq& r, int32_t uva_cap) -> bool {
        if (r.force_solo || !r.sel.empty()) return false;
        // Strict JSON Schema FSM, pre-prefill strip_noise, and confidence_audit run cleanly in solo path!
        if (r.sp.json_schema_fsm != nullptr || r.sp.strip_noise_prefill || r.sp.confidence_audit) return false;
        // English prose averages ~5 B/tok -> 6 B/tok comfortably admits up to uva_cap (4K or 8K) prompts!
        if (r.prompt.size() > static_cast<size_t>(uva_cap) * 6) return false;
        return true;
    };

    while (true) {
        // 1. When idle, check queue & route pure solo requests straight to Solo Speculative Decode.
        if (active_count == 0) {
            size_t qsz = 0;
            {
                std::unique_lock<std::mutex> lk(req_mu_);
                if (pending_reqs_.empty()) {
                    active_slots_telemetry_.store(0);
                    engine_busy_ = false;
                    req_cv_.notify_all();
                    return;
                }
                qsz = pending_reqs_.size();
            }
            // Adaptive Burst-Settle Coalesce:
            //   - Long solo prompts (>16 KiB) never enter batch -> 0 ms wait!
            //   - Short solo prompt: brief 2 ms probe; if a concurrent burst (>=2) forms, wait in 1 ms ticks
            //     up to 8 ms until queue size stabilizes for 2 ms (or hits 16) so ALL 8/16 concurrent clients
            //     land together in ONE packed prefill AND C=16 gets all 16 slots in Hot-VRAM (0 PCIe UVA KV reads!).
            bool solo_long = false;
            {
                std::lock_guard<std::mutex> lk(req_mu_);
                solo_long = (qsz == 1 && !pending_reqs_.empty() && pending_reqs_[0]->prompt.size() > 16384);
            }
            if (!solo_long) {
                if (qsz == 1) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    std::lock_guard<std::mutex> lk(req_mu_);
                    qsz = pending_reqs_.size();
                }
                if (qsz >= 2 && qsz < 16) {
                    int stable_ticks = 0;
                    for (int tick = 0; tick < 12 && qsz < 16; ++tick) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        size_t nsz = 0;
                        {
                            std::lock_guard<std::mutex> lk(req_mu_);
                            nsz = pending_reqs_.size();
                        }
                        if (nsz == qsz) {
                            if (++stable_ticks >= 4) break;
                        } else {
                            qsz = nsz;
                            stable_ticks = 0;
                        }
                    }
                }
            }
            std::shared_ptr<PendingHttpReq> solo_req;
            size_t burst_sz = 0;
            {
                std::unique_lock<std::mutex> lk(req_mu_);
                if (pending_reqs_.empty()) {
                    active_slots_telemetry_.store(0);
                    engine_busy_ = false;
                    req_cv_.notify_all();
                    return;
                }
                // 4-tier anti-starvation priority sort (wait>=5s -> priority 0..3 -> shorter prompt)
                const auto now_sort = std::chrono::steady_clock::now();
                std::stable_sort(pending_reqs_.begin(), pending_reqs_.end(),
                    [&](const std::shared_ptr<PendingHttpReq>& a, const std::shared_ptr<PendingHttpReq>& b) {
                        const bool a_starved = std::chrono::duration<double>(now_sort - a->enqueue_tp).count() >= 5.0;
                        const bool b_starved = std::chrono::duration<double>(now_sort - b->enqueue_tp).count() >= 5.0;
                        if (a_starved != b_starved) return a_starved;
                        if (a->sp.priority != b->sp.priority) {
                            return static_cast<int32_t>(a->sp.priority) < static_cast<int32_t>(b->sp.priority);
                        }
                        return a->prompt.size() < b->prompt.size();
                    });
                burst_sz = pending_reqs_.size();

                // Cap continuous-batch admission to fast VRAM stride (up to 8192 on 4x7900XTX, 3072 on 4x2080Ti)
                // or at most kBatchUvaStride (4096) in PCIe-UVA so >4K..15K+ dense PCIe-UVA prompts NEVER enter
                // multi-slot batching and poison short concurrent users (which previously collapsed 65 -> 12.6 tok/s!).
                const int32_t kv_slot_cap_pre = kv_caches_[0] ? std::clamp<int32_t>(kv_caches_[0]->layer(0).max_slots, 4, 16) : 16;
                const int32_t vram_total_pre  = kv_caches_[0] ? kv_caches_[0]->max_vram_seq_len() : 8192;
                const int32_t vslots_pre      = (burst_sz > 8) ? kv_slot_cap_pre : std::min<int32_t>(8, kv_slot_cap_pre);
                const int32_t vstride_pre     = std::max<int32_t>((burst_sz > 8) ? 512 : kBatchVramStride, vram_total_pre / vslots_pre);
                const int32_t cand_uva_cap    = std::min<int32_t>(kMaxBatchUvaStride, std::max<int32_t>(vstride_pre, kBatchUvaStride));
                if (burst_sz == 1 || !is_batch_eligible(*pending_reqs_.front(), cand_uva_cap)) {
                    solo_req = pending_reqs_.front();
                    pending_reqs_.erase(pending_reqs_.begin());
                    waiting_requests_telemetry_.store(static_cast<int32_t>(pending_reqs_.size()), std::memory_order_relaxed);
                }
            }
            if (solo_req) {
                const int32_t kv_slot_cap_h = kv_caches_[0] ? std::clamp<int32_t>(kv_caches_[0]->layer(0).max_slots, 4, 16) : 16;
                const int32_t vram_total_h  = kv_caches_[0] ? kv_caches_[0]->max_vram_seq_len() : 8192;
                const int32_t uva_total_h   = kv_caches_[0] ? std::max<int32_t>(kv_caches_[0]->max_uva_seq_len(), kInitUvaSeqLen) : kInitUvaSeqLen;
                const int32_t max_vslots_h  = std::min<int32_t>(8, kv_slot_cap_h);
                const int32_t vstride_h     = std::max<int32_t>(kBatchVramStride, vram_total_h / max_vslots_h);
                const int32_t ustride_h     = std::min<int32_t>(kMaxBatchUvaStride, std::max<int32_t>(vstride_h, kBatchUvaStride));
                const bool can_handoff = !solo_req->force_solo && solo_req->sel.empty() &&
                                         solo_req->sp.json_schema_fsm == nullptr &&
                                         !solo_req->sp.strip_noise_prefill &&
                                         !solo_req->sp.confidence_audit;
                SoloHandoffState handoff{};
                handoff.max_handoff_pos = ustride_h;

                active_slots_telemetry_.store(1);
                std::string rep;
                double tps = 0.0;
                GenerateOutcome oc{};
                Status st = generate(solo_req->prompt, solo_req->sp, *solo_req->adapters, solo_req->sel,
                                     rep, &tps, solo_req->use_cuda_graph, false, solo_req->use_speculative,
                                     solo_req->uncensor_override, solo_req->on_token, &oc,
                                     can_handoff ? &handoff : nullptr);
                if (!handoff.handed_off) {
                    solo_req->prom.set_value({st, std::move(rep), tps, oc});
                    active_slots_telemetry_.store(0);
                    continue;
                }
                // Zero-Copy Solo -> Continuous Batch Slot 0 Promotion!
                // Slot 0 shares exact offset 0 with Solo KV; migrate to UVA only if pos exceeds cur_vram_stride.
                max_vram_slots  = max_vslots_h;
                cur_vram_stride = vstride_h;
                cur_uva_stride  = ustride_h;
                max_batch_slots = std::min<int32_t>(kv_slot_cap_h, std::max<int32_t>(1, uva_total_h / cur_uva_stride));

                auto& sl0 = slots[0];
                sl0 = ContinuousSlot{};
                sl0.active = true;
                sl0.slot_id = 0;
                sl0.in_uva = false;
                sl0.req = solo_req;
                sl0.eff_sp = solo_req->sp;
                sl0.eff_sp.enable_thinking = handoff.in_thinking;
                sl0.prompt_ids = std::move(handoff.prompt_ids);
                sl0.gen = std::move(handoff.generated);
                sl0.hist = std::move(handoff.history);
                sl0.cur_tok = handoff.next_tok;
                sl0.cur_pos = handoff.pos;
                sl0.pf_off = static_cast<int32_t>(sl0.prompt_ids.size());
                sl0.pf_done = true;
                sl0.unc_flag = resolve_uncensor(solo_req->uncensor_override) ? 1 : 0;
                sl0.in_thinking = handoff.in_thinking;
                sl0.think_toks = handoff.think_toks;
                sl0.think_budget = handoff.think_budget;
                sl0.phase_tok_start = handoff.phase_tok_start;
                sl0.thinking_forced_closed = handoff.forced_close_think;
                sl0.thinking_loop_broken = handoff.thinking_loop_broken;
                sl0.stop_tail = std::move(handoff.stop_tail);
                sl0.max_stop_len = handoff.max_stop_len;
                sl0.t_dec_start = handoff.t_dec_start;
                sl0.dec_started = true;
                sl0.anchor_h_ready = false;
                if (sl0.cur_pos + 16 >= cur_vram_stride && cur_uva_stride > cur_vram_stride) {
                    migrate_slot_vram_to_uva(0, sl0.cur_pos, cur_vram_stride, cur_uva_stride);
                    sl0.in_uva = true;
                }
                sl0.spec_mem = std::make_unique<SpecMemDrafter>();
                sl0.spec_mem->reset_sequence(sl0.prompt_ids);
                sl0.spec_mem->append_accepted(sl0.gen);
                active_count = 1;
                active_slots_telemetry_.store(1);
                // Fall straight through to Step 2 to immediately admit waiting concurrent requests!
            } else {
                // Fresh burst with 0 active slots: select optimal collision-free VRAM + bounded UVA FTL partition
                // (VRAM uses full --max-seq up to 8192/slot on 4x7900XTX; PCIe-UVA capped to <=4096/slot to stop HOL poison!)
                const int32_t kv_slot_cap = kv_caches_[0] ? std::clamp<int32_t>(kv_caches_[0]->layer(0).max_slots, 4, 16) : 16;
                const int32_t vram_total  = kv_caches_[0] ? kv_caches_[0]->max_vram_seq_len() : 8192;
                const int32_t uva_total   = kv_caches_[0] ? std::max<int32_t>(kv_caches_[0]->max_uva_seq_len(), kInitUvaSeqLen) : kInitUvaSeqLen;
                if (burst_sz > 8 && kv_slot_cap > 8) {
                    max_vram_slots  = kv_slot_cap;
                    cur_vram_stride = std::max<int32_t>(512, vram_total / max_vram_slots);
                } else {
                    max_vram_slots  = std::min<int32_t>(8, kv_slot_cap);
                    cur_vram_stride = std::max<int32_t>(kBatchVramStride, vram_total / max_vram_slots);
                }
                cur_uva_stride  = std::min<int32_t>(kMaxBatchUvaStride, std::max<int32_t>(cur_vram_stride, kBatchUvaStride));
                max_batch_slots = std::min<int32_t>(kv_slot_cap, std::max<int32_t>(1, uva_total / cur_uva_stride));
            }
        }

        // 2. Dynamic Slot Admission (4-tier anti-starvation priority + SRTF short-prompt preference).
        while (active_count < max_batch_slots) {
            std::shared_ptr<PendingHttpReq> cand;
            {
                std::unique_lock<std::mutex> lk(req_mu_);
                if (pending_reqs_.empty()) break;
                const auto now = std::chrono::steady_clock::now();
                // Anti-starvation drain gate for non-batch-eligible (long/solo/JSON-FSM) requests:
                // if any queued solo-only request has waited >= 5.0 s while a batch is active, pause
                // admitting new short requests so active_count drains cleanly to 0 instead of starving
                // the long request for 80-90 s under continuous short load!
                if (active_count > 0) {
                    bool solo_starved = false;
                    for (const auto& r : pending_reqs_) {
                        if (!is_batch_eligible(*r, cur_uva_stride) &&
                            std::chrono::duration<double>(now - r->enqueue_tp).count() >= 5.0) {
                            solo_starved = true;
                            break;
                        }
                    }
                    if (solo_starved) break;
                }
                int pick = -1;
                int32_t best_prio = 99;
                size_t best_len = SIZE_MAX;
                // First honor starvation guard: any eligible request waiting >= 5 s goes immediately.
                for (size_t i = 0; i < pending_reqs_.size(); ++i) {
                    if (!is_batch_eligible(*pending_reqs_[i], cur_uva_stride)) continue;
                    double wait_s = std::chrono::duration<double>(now - pending_reqs_[i]->enqueue_tp).count();
                    if (wait_s >= 5.0) { pick = static_cast<int>(i); break; }
                }
                // Otherwise pick highest priority (0=CRITICAL .. 3=BACKGROUND), breaking ties by shortest prompt (SRTF).
                if (pick < 0) {
                    for (size_t i = 0; i < pending_reqs_.size(); ++i) {
                        if (!is_batch_eligible(*pending_reqs_[i], cur_uva_stride)) continue;
                        const int32_t pr = static_cast<int32_t>(pending_reqs_[i]->sp.priority);
                        const size_t plen = pending_reqs_[i]->prompt.size();
                        if (pr < best_prio || (pr == best_prio && plen < best_len)) {
                            best_prio = pr;
                            best_len = plen;
                            pick = static_cast<int>(i);
                        }
                    }
                }
                if (pick < 0) break;
                cand = pending_reqs_[pick];
                pending_reqs_.erase(pending_reqs_.begin() + pick);
                waiting_requests_telemetry_.store(static_cast<int32_t>(pending_reqs_.size()), std::memory_order_relaxed);
            }
            // Drop immediately if client already disconnected while queued!
            if (cand->sp.cancel_check && cand->sp.cancel_check()) {
                disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
                cand->prom.set_value({Status::Error("client disconnected"), "", 0.0, GenerateOutcome{}});
                continue;
            }

            auto toks = tokenizer_.encode(cand->prompt, false);
            if (toks.empty()) {
                cand->prom.set_value({Status::Error("Empty tokenized prompt"), "", 0.0, GenerateOutcome{}});
                continue;
            }
            // If exact token count exceeds cur_uva_stride capacity, run solo 1M UVA when idle (or defer until drained).
            if (static_cast<int32_t>(toks.size()) >= cur_uva_stride - 16) {
                if (active_count == 0) {
                    active_slots_telemetry_.store(1);
                    std::string rep;
                    double tps = 0.0;
                    GenerateOutcome oc{};
                    Status st = generate(cand->prompt, cand->sp, *cand->adapters, cand->sel,
                                         rep, &tps, cand->use_cuda_graph, false, cand->use_speculative,
                                         cand->uncensor_override, cand->on_token, &oc);
                    cand->prom.set_value({st, std::move(rep), tps, oc});
                    active_slots_telemetry_.store(0);
                    continue;
                }
                cand->force_solo = true;
                std::unique_lock<std::mutex> lk(req_mu_);
                pending_reqs_.insert(pending_reqs_.begin(), cand);
                waiting_requests_telemetry_.store(static_cast<int32_t>(pending_reqs_.size()), std::memory_order_relaxed);
                break;
            }

            const bool prefer_uva = (static_cast<int32_t>(toks.size()) >= cur_vram_stride);
            int free_slot = -1;
            if (prefer_uva) {
                for (int s = max_vram_slots; s < max_batch_slots; ++s) { if (!slots[s].active) { free_slot = s; break; } }
                if (free_slot < 0) {
                    for (int s = 0; s < std::min(max_vram_slots, max_batch_slots); ++s) { if (!slots[s].active) { free_slot = s; break; } }
                }
            } else {
                for (int s = 0; s < std::min(max_vram_slots, max_batch_slots); ++s) { if (!slots[s].active) { free_slot = s; break; } }
                if (free_slot < 0) {
                    for (int s = max_vram_slots; s < max_batch_slots; ++s) { if (!slots[s].active) { free_slot = s; break; } }
                }
            }
            if (free_slot < 0) {
                cand->force_solo = true;
                std::unique_lock<std::mutex> lk(req_mu_);
                pending_reqs_.insert(pending_reqs_.begin(), cand);
                break;
            }

            auto& sl = slots[free_slot];
            sl = ContinuousSlot{};
            sl.active = true;
            sl.slot_id = free_slot;
            sl.in_uva = (free_slot >= max_vram_slots || static_cast<int32_t>(toks.size()) >= cur_vram_stride);
            sl.req = cand;
            sl.eff_sp = cand->sp;
            sl.prompt_ids = std::move(toks);
            sl.hist = sl.prompt_ids;
            sl.pf_off = 0;
            sl.pf_done = false;
            sl.cur_tok = cfg_.eos_token_id;
            sl.cur_pos = 0;
            sl.unc_flag = resolve_uncensor(cand->uncensor_override) ? 1 : 0;
            // Multi-Slot Tier-3 DDR4 Prefix Reuse (0 B VRAM, exact SWA-512 Rewind parity!)
            if (sl.prompt_ids.size() >= 128 && !tier3_cache_.empty()) {
                std::string b_key;
                const std::string& eff_ten = !cand->sp.tenant_scope.empty() ? cand->sp.tenant_scope : current_tenant_scope_;
                if (!eff_ten.empty()) {
                    char tbuf[24];
                    std::snprintf(tbuf, sizeof(tbuf), "T:%016llx;",
                                  static_cast<unsigned long long>(compute_tenant_isolation_tag(eff_ten)));
                    b_key += tbuf;
                }
                b_key += (sl.unc_flag != 0) ? "U:1;" : "U:0;";
                int32_t matched_t3 = 0;
                const int32_t eff_stride = sl.in_uva ? cur_uva_stride : cur_vram_stride;
                if (restore_tier3_prefix_to_slot(sl.prompt_ids, b_key, sl.slot_id, sl.in_uva, eff_stride, matched_t3) &&
                    matched_t3 >= 64) {
                    sl.pf_off = matched_t3;
                    sl.cur_pos = matched_t3;
                    sl.cached_tokens = matched_t3;
                }
            }
            sl.in_thinking = cand->sp.enable_thinking;
            sl.think_toks = 0;
            sl.phase_tok_start = 0;
            sl.think_budget = tp4_detail::compute_think_budget(
                cand->sp.max_new_tokens, cand->sp.max_thinking_tokens, &cand->prompt,
                static_cast<int32_t>(sl.prompt_ids.size()));
            if (!cand->on_token && !cand->sp.stop_sequences.empty()) {
                for (const auto& ss : cand->sp.stop_sequences) {
                    if (ss.size() > sl.max_stop_len) sl.max_stop_len = ss.size();
                }
            }
            ++active_count;
            active_slots_telemetry_.store(active_count);
        }

        if (active_count == 0) continue;

        // Solo KV cache is now overwritten by multi-slot layout (Tier-3 DDR4 cache remains intact!).
        cached_prefix_tokens_.clear();
        cached_kv_end_pos_ = 0;
        invalidate_mm_prefix_cache();
        invalidate_l1_uva_cache();
        use_uva_kv_ = false;

        // 3. Initial Burst Coalesced Prefill (when decoding_count == 0) OR
        //    Mid-Stream 512-Token Chunked Prefill Interleaving (when decoding_count > 0)!
        int32_t decoding_count = 0;
        int32_t pending_pf_count = 0;
        for (int s = 0; s < 16; ++s) {
            if (!slots[s].active) continue;
            if (slots[s].pf_done) ++decoding_count;
            else ++pending_pf_count;
        }

        if (pending_pf_count > 0) {
            // Grouped Base/Uncensored Pack Fast Prefill!
            //   - Initial burst (decoding_count == 0): pack up to 4096 tokens across all pending slots.
            //   - Mid-stream short-request preemption (decoding_count > 0): pack newly arrived short
            //     requests (<= 1024 tok each, <= 1536 total) together in 1 shot so short chat users
            //     never serialize behind long chunked prefills!
            const int32_t pack_budget = (decoding_count == 0) ? 4096 : 1536;
            const int32_t max_each_pf = (decoding_count == 0) ? 4096 : 1024;
            if (pending_pf_count >= 2) {
                static const std::vector<int32_t> kEmptyPfHist;
                for (int u = 0; u <= 1; ++u) {
                    std::vector<int32_t> pack_slots;
                    std::vector<std::vector<int32_t>> pack_seqs;
                    std::vector<uint8_t> pack_uva;
                    std::vector<const SamplingParams*> pack_sps;
                    std::vector<const std::vector<int32_t>*> pack_hists;
                    int32_t sum_m = 0;
                    auto flush_pack = [&]() {
                        if (pack_slots.size() >= 2) {
                            touch_progress();
                            set_uncensor_runtime_flag(u != 0);
                            std::vector<int32_t> first_toks;
                            if (prefill_packed_slots(pack_seqs, pack_slots, first_toks, &pack_uva,
                                                     cur_vram_stride, cur_uva_stride, &pack_sps, &pack_hists)) {
                                const auto now_dec = std::chrono::steady_clock::now();
                                for (size_t i = 0; i < pack_slots.size(); ++i) {
                                    auto& sl = slots[pack_slots[i]];
                                    sl.cur_tok = first_toks[i];
                                    sl.cur_pos = static_cast<int32_t>(sl.prompt_ids.size());
                                    sl.pf_off  = sl.cur_pos;
                                    sl.pf_done = true;
                                    sl.t_dec_start = now_dec;
                                    sl.dec_started = true;
                                    // Keep 0ms SpecMem active up to C<=8 (only 73 MB host RAM total on 192-256 GB servers!)
                                    if (active_count <= 8) {
                                        sl.spec_mem = std::make_unique<SpecMemDrafter>();
                                        sl.spec_mem->reset_sequence(sl.prompt_ids);
                                        if (!sl.req->sp.prediction_text.empty()) {
                                            auto pids = tokenizer_.encode(sl.req->sp.prediction_text, false);
                                            if (!pids.empty()) sl.spec_mem->seed_prediction(pids);
                                        }
                                    }
                                }
                                decoding_count += static_cast<int32_t>(pack_slots.size());
                                pending_pf_count -= static_cast<int32_t>(pack_slots.size());
                            }
                        }
                        pack_slots.clear(); pack_seqs.clear(); pack_uva.clear(); pack_sps.clear(); pack_hists.clear(); sum_m = 0;
                    };
                    for (int s = 0; s < 16; ++s) {
                        if (!slots[s].active || slots[s].pf_done || slots[s].pf_off != 0) continue;
                        if (slots[s].unc_flag != static_cast<uint8_t>(u)) continue;
                        const int32_t plen = static_cast<int32_t>(slots[s].prompt_ids.size());
                        if (plen <= 0 || plen > max_each_pf) continue;
                        if (!pack_slots.empty() && sum_m + plen > pack_budget) flush_pack();
                        pack_slots.push_back(s);
                        pack_seqs.push_back(slots[s].prompt_ids);
                        pack_uva.push_back(slots[s].in_uva ? 1 : 0);
                        pack_sps.push_back(&slots[s].req->sp);
                        pack_hists.push_back(&kEmptyPfHist);
                        sum_m += plen;
                    }
                    flush_pack();
                }
            }

            if (pending_pf_count > 0) {
                // When decoding_count == 0 (initial burst): prefill ALL initial slots in full-speed
                // SP2 chunks so all B users enter decode together (1 Static CUDA Graph capture at B!).
                // When decoding_count > 0 (mid-stream arrival): run ONLY ONE 512-tok SP2 chunk so
                // actively streaming users never stall > ~105 ms!
                const bool initial_burst = (decoding_count == 0);
                const int32_t max_slices = initial_burst ? pending_pf_count : 1;
                for (int32_t sc = 0; sc < max_slices; ++sc) {
                    int pick_s = -1;
                    int32_t best_rem = INT32_MAX;
                    for (int s = 0; s < 16; ++s) {
                        if (!slots[s].active || slots[s].pf_done) continue;
                        int32_t rem = static_cast<int32_t>(slots[s].prompt_ids.size()) - slots[s].pf_off;
                        if (rem < best_rem) { best_rem = rem; pick_s = s; }
                    }
                    if (pick_s < 0) break;
                    auto& sl = slots[pick_s];
                    if (sl.req->sp.cancel_check && sl.req->sp.cancel_check()) {
                        disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
                        finish_slot(sl, Status::Error("client disconnected"), true, false, false);
                        --pending_pf_count;
                        continue;
                    }
                    if (sl.pf_off == 0 && sl.prompt_ids.size() >= 512 && !tier3_cache_.empty()) {
                        std::string b_key;
                        const std::string& eff_ten = !sl.req->sp.tenant_scope.empty() ? sl.req->sp.tenant_scope : current_tenant_scope_;
                        if (!eff_ten.empty()) {
                            char tbuf[24];
                            std::snprintf(tbuf, sizeof(tbuf), "T:%016llx;",
                                          static_cast<unsigned long long>(compute_tenant_isolation_tag(eff_ten)));
                            b_key += tbuf;
                        }
                        b_key += (sl.unc_flag != 0) ? "U:1;" : "U:0;";
                        int32_t matched_t3 = 0;
                        const int32_t eff_stride = sl.in_uva ? cur_uva_stride : cur_vram_stride;
                        if (restore_tier3_prefix_to_slot(sl.prompt_ids, b_key, sl.slot_id, sl.in_uva, eff_stride, matched_t3) &&
                            matched_t3 >= 64) {
                            sl.pf_off = matched_t3;
                            sl.cur_pos = matched_t3;
                        }
                    }
                    touch_progress();
                    set_uncensor_runtime_flag(sl.unc_flag != 0);
                    const int32_t psize = static_cast<int32_t>(sl.prompt_ids.size());
                    const int32_t rem = psize - sl.pf_off;
                    // Short-request 1-shot completion (rem <= 1024) + multi-backlog 1024 slice!
                    const int32_t dyn_slice = (pending_pf_count >= 2 || rem <= 1024) ? 1024 : kPrefillInterleaveChunk;
                    const int32_t chunk_lim = initial_burst ? 2048 : dyn_slice;
                    const int32_t take = std::min(chunk_lim, rem);
                    const bool is_last = (sl.pf_off + take == psize);
                    std::vector<int32_t> slice(sl.prompt_ids.begin() + sl.pf_off,
                                               sl.prompt_ids.begin() + sl.pf_off + take);
                    const auto& rsp = sl.req->sp;
                    const bool want_sample = is_last && !rsp.greedy && rsp.temperature > 0.01f;
                    std::vector<float> tmp_logits;
                    if (want_sample) tmp_logits.resize(cfg_.vocab_size);
                    int32_t tok = prefill_tokens_batched(
                        slice, sl.pf_off, !want_sample, want_sample ? &tmp_logits : nullptr, sl.slot_id,
                        sl.in_uva, sl.in_uva ? cur_uva_stride : cur_vram_stride, is_last);
                    if (want_sample) {
                        std::vector<int32_t> idx(tmp_logits.size());
                        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int32_t>(i);
                        const size_t k256 = std::min<size_t>(256, idx.size());
                        std::partial_sort(idx.begin(), idx.begin() + k256, idx.end(),
                                          [&](int32_t x, int32_t y) { return tmp_logits[x] > tmp_logits[y]; });
                        std::pair<float, int32_t> cands[256];
                        for (size_t i = 0; i < k256; ++i) cands[i] = {tmp_logits[idx[i]], idx[i]};
                        static const std::vector<int32_t> kEmptyGen;
                        tok = TokenSampler::sample_top256_coupled_gumbel(
                            cands, static_cast<int32_t>(k256), kEmptyGen, rsp, psize - 1);
                    }
                    sl.pf_off += take;
                    if (is_last) {
                        sl.cur_tok = tok;
                        sl.cur_pos = psize;
                        sl.pf_done = true;
                        sl.t_dec_start = std::chrono::steady_clock::now();
                        sl.dec_started = true;
                        // Snapshot completed >= 512-tok batch prompts into Tier-3 DDR4 for subsequent concurrent users!
                        if (psize >= 512) {
                            std::string b_key;
                            const std::string& eff_ten = !sl.req->sp.tenant_scope.empty() ? sl.req->sp.tenant_scope : current_tenant_scope_;
                            if (!eff_ten.empty()) {
                                char tbuf[24];
                                std::snprintf(tbuf, sizeof(tbuf), "T:%016llx;",
                                              static_cast<unsigned long long>(compute_tenant_isolation_tag(eff_ten)));
                                b_key += tbuf;
                            }
                            b_key += (sl.unc_flag != 0) ? "U:1;" : "U:0;";
                            save_tier3_prefix_from_slot(sl.prompt_ids, b_key, sl.slot_id, sl.in_uva,
                                                        sl.in_uva ? cur_uva_stride : cur_vram_stride, tok);
                        }
                        sl.spec_mem = std::make_unique<SpecMemDrafter>();
                        sl.spec_mem->reset_sequence(sl.prompt_ids);
                        if (!sl.req->sp.prediction_text.empty()) {
                            auto pids = tokenizer_.encode(sl.req->sp.prediction_text, false);
                            if (!pids.empty()) sl.spec_mem->seed_prediction(pids);
                        }
                        ++decoding_count;
                        --pending_pf_count;
                    }
                }
            }
        }

        // 4. Single-Step TP4 Interleave (eliminates double-decode drift on Staggered C4!)
        const int32_t dec_steps = (decoding_count > 0) ? 1 : 0;
        for (int32_t ds = 0; ds < dec_steps; ++ds) {
            int32_t active_slots[16];
            int32_t toks_in[16], pos_in[16], slot_in[16], toks_out[16];
            uint8_t unc_in[16], uva_in[16];
            const SamplingParams* sp_ptrs[16];
            const std::vector<int32_t>* hist_ptrs[16];
            int32_t active_B = 0;

            for (int s = 0; s < 16; ++s) {
                auto& sl = slots[s];
                if (!sl.active || !sl.pf_done) continue;
                const auto& rsp = sl.req->sp;
                if (rsp.cancel_check && rsp.cancel_check()) {
                    disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
                    finish_slot(sl, Status::Error("client disconnected"), true, false, false);
                    continue;
                }
                if (sl.cur_tok == cfg_.eos_token_id) {
                    if (sl.in_thinking && !think_end_toks_.empty() &&
                        static_cast<int32_t>(sl.gen.size()) + static_cast<int32_t>(think_end_toks_.size()) + 16 < rsp.max_new_tokens) {
                        sl.cur_tok = think_end_toks_[0];
                        sl.in_thinking = false;
                        sl.thinking_forced_closed = true;
                        sl.phase_tok_start = sl.gen.size();
                        thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        finish_slot(sl, Status::OK(), true, false, false);
                        continue;
                    }
                }
                if (static_cast<int32_t>(sl.gen.size()) >= rsp.max_new_tokens ||
                    sl.cur_pos >= cur_uva_stride - 1) {
                    finish_slot(sl, Status::OK(), false, true, false);
                    continue;
                }
                sl.gen.push_back(sl.cur_tok);
                sl.hist.push_back(sl.cur_tok);
                if (sl.spec_mem) sl.spec_mem->append_accepted({sl.cur_tok});
                if (sl.req->on_token && !sl.req->on_token(sl.cur_tok)) {
                    finish_slot(sl, Status::OK(), true, false, false);
                    continue;
                }
                if (sl.max_stop_len > 0 && !sl.in_thinking) {
                    sl.stop_tail += tokenizer_.decode_token(sl.cur_tok);
                    bool matched_stop = false;
                    for (const auto& ss : rsp.stop_sequences) {
                        if (!ss.empty() && sl.stop_tail.find(ss) != std::string::npos) {
                            matched_stop = true;
                            break;
                        }
                    }
                    if (matched_stop) {
                        finish_slot(sl, Status::OK(), true, false, false);
                        continue;
                    }
                    if (sl.stop_tail.size() > sl.max_stop_len + 64) {
                        sl.stop_tail.erase(0, sl.stop_tail.size() - (sl.max_stop_len + 32));
                    }
                }
                if (sl.in_thinking) {
                    ++sl.think_toks;
                    if (!think_end_toks_.empty() && sl.cur_tok == think_end_toks_[0]) {
                        sl.in_thinking = false;
                        sl.eff_sp.enable_thinking = false;
                        sl.phase_tok_start = sl.gen.size();
                    }
                }
                const bool loop_now = rsp.loop_guard && detect_repetition_loop(sl.gen, sl.in_thinking, sl.phase_tok_start, &tokenizer_);
                if (sl.in_thinking && (should_close_think_slot(sl, sl.cur_tok) || loop_now) && !think_end_toks_.empty()) {
                    sl.inject_think_end_next = true;
                    sl.in_thinking = false;
                    sl.eff_sp.enable_thinking = false;
                    sl.thinking_forced_closed = true;
                    sl.phase_tok_start = sl.gen.size();
                    thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
                    if (loop_now) {
                        sl.thinking_loop_broken = true;
                        loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (!sl.in_thinking && loop_now) {
                    loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
                    finish_slot(sl, Status::OK(), false, false, true);
                    continue;
                }

                if (static_cast<int32_t>(sl.gen.size()) >= rsp.max_new_tokens) {
                    finish_slot(sl, Status::OK(), false, true, false);
                    continue;
                }
                // Seamless live VRAM -> UVA migration (4-slot margin for K<=3 batch spec; skip if UVA stride <= VRAM stride!)
                if (!sl.in_uva && cur_uva_stride > cur_vram_stride && sl.cur_pos + 4 >= cur_vram_stride) {
                    migrate_slot_vram_to_uva(sl.slot_id, sl.cur_pos, cur_vram_stride, cur_uva_stride);
                    sl.in_uva = true;
                }
                if (sl.cur_pos + 4 >= (sl.in_uva ? cur_uva_stride : cur_vram_stride)) {
                    finish_slot(sl, Status::OK(), false, true, false);
                    continue;
                }
                active_slots[active_B] = s;
                toks_in[active_B]      = sl.cur_tok;
                pos_in[active_B]       = sl.cur_pos++;
                slot_in[active_B]      = sl.slot_id;
                unc_in[active_B]       = sl.unc_flag;
                uva_in[active_B]       = sl.in_uva ? 1 : 0;
                sp_ptrs[active_B]      = &sl.eff_sp;
                hist_ptrs[active_B]    = &sl.hist;
                ++active_B;
            }
            if (active_B == 0) break;

            touch_progress();
            // Wide-Batch (M<=32) Per-Slot Batch-Isolated SpecMem (K<=3) + Batched DFly2.1 K=1 (C=2..16!)
            //   - Each slot queries its own isolated SpecMem (0ms CPU, 0 cross-tenant bleed) for up to K=3 copy tokens.
            //   - Non-SpecMem slots get Batched DFly2.1 K=1 (now supporting ALL C=2..16 up to M_tot=32!).
            //   - Latency-calibrated gate dynamically disables DFly (while keeping 0ms SpecMem ON!) if DFly acc is low.
            static thread_local double bspec_acc_ema = 0.65;
            static thread_local int32_t bspec_cooldown = 0;
            static thread_local double bspec_ms_ema[17]  = {0, 14.5, 17, 19, 21, 24, 27, 30, 34, 37, 39, 41, 43, 45, 47, 49, 51};
            static thread_local double nospec_ms_ema[17] = {0, 12.0, 14, 15.5, 17, 19, 21, 23, 25, 27, 28, 29, 30, 31, 32, 33.5, 35};
            static thread_local bool   bspec_seen[17]    = {};
            static thread_local bool   nospec_seen[17]   = {};
            static thread_local bool   bspec_pcie_init   = false;
            if (pcie_only_ && !bspec_pcie_init) {
                bspec_pcie_init = true;
                static constexpr double kPcieSpec[17]   = {0, 17.5, 22, 25, 29, 32, 35, 38, 41, 44, 46, 48, 50, 52, 54, 56, 58};
                static constexpr double kPcieNoSpec[17] = {0, 14.5, 17, 19, 21, 23, 25, 27, 29, 31, 32, 33, 34, 35, 36, 37, 38};
                for (int i = 1; i <= 16; ++i) {
                    if (!bspec_seen[i])  bspec_ms_ema[i]  = kPcieSpec[i];
                    if (!nospec_seen[i]) nospec_ms_ema[i] = kPcieNoSpec[i];
                }
            }
            static thread_local int32_t bspec_burst_steps = 0;
            static thread_local int32_t bspec_prev_B = 0;
            // Only reset EMA when entering a larger/fresh burst (NEVER reset cooldown during drain B=16->15->...->1!)
            if (active_B > bspec_prev_B) {
                bspec_acc_ema = 0.65;
                bspec_cooldown = 0;
                bspec_burst_steps = 0;
            }
            bspec_prev_B = active_B;
            const char* bspec_env = std::getenv("HUATENG_BATCH_SPEC");
            const bool bspec_allowed = (!bspec_env || std::atoi(bspec_env) != 0);

            // Hardware-calibrated concurrency spec policy (now includes active_B == 1 so batch tails NEVER
            // drop to non-speculative M=1! Requires valid anchor_h_ready on all slots needing DFly).
            const char* dfly_b_env = std::getenv("HUATENG_BATCH_DFLY_MAX_B");
            const int32_t def_dfly_max_b = expert_cache_enabled_ ? 3 : 6;
            const int32_t dfly_max_b = dfly_b_env ? std::clamp(std::atoi(dfly_b_env), 0, 8) : def_dfly_max_b;
            bool all_anchors_ready = true;
            for (int a = 0; a < active_B; ++a) {
                if (!slots[active_slots[a]].anchor_h_ready) { all_anchors_ready = false; break; }
            }
            bool dfly_allowed_now = dfly_[0].loaded && spec_[0].batch_anchor_h && all_anchors_ready &&
                                    bspec_allowed && active_B >= 1 && active_B <= dfly_max_b;
            if (dfly_allowed_now && bspec_cooldown > 0) {
                --bspec_cooldown;
                dfly_allowed_now = false;
            }

            std::array<std::vector<int32_t>, 16> slot_drafts;
            std::array<SpecMemDrafter::ProposeHit, 16> slot_mem_hits{};
            std::array<bool, 16> slot_used_mem{};
            int32_t dfly_idx[16], dfly_toks[16], dfly_pos[16], dfly_slot[16];
            uint8_t dfly_uva[16], dfly_unc[16];
            int32_t n_dfly_need = 0;
            int32_t total_drafts = 0;

            if (bspec_allowed && active_B >= 1 && active_B <= 16) {
                bool all_slots_safe_k1 = true;
                bool all_slots_safe_k3 = (active_B <= 8 && active_B * 4 <= 32);
                int32_t k3_mem_hits = 0;
                std::array<std::vector<int32_t>, 16> cand_k3;
                std::array<SpecMemDrafter::ProposeHit, 16> cand_hits{};

                for (int a = 0; a < active_B; ++a) {
                    const auto& sl = slots[active_slots[a]];
                    const auto& rsp = sl.req->sp;
                    const int32_t rem_gen = rsp.max_new_tokens - static_cast<int32_t>(sl.gen.size());
                    const int32_t rem_kv  = (cur_uva_stride - 2) - pos_in[a];
                    if (sl.inject_think_end_next || rem_gen <= 0 || rem_kv <= 0) {
                        all_slots_safe_k1 = false;
                        all_slots_safe_k3 = false;
                        continue;
                    }
                    if (rem_gen < 3 || rem_kv < 3) all_slots_safe_k3 = false;
                    if (sl.spec_mem) {
                        const int32_t want_k = all_slots_safe_k3 ? 3 : 1;
                        auto hit = sl.spec_mem->propose(want_k, cand_k3[a], /*min_order=*/3);
                        if (hit.order >= 3 && !cand_k3[a].empty()) {
                            cand_hits[a] = hit;
                            if (static_cast<int32_t>(cand_k3[a].size()) >= 3) ++k3_mem_hits;
                        }
                    }
                }

                // Adaptive Mixed-Workload Per-Slot K_s Speculation (clean CUDA Graph buckets only!):
                //   - Replaces rigid "all slots must hit SpecMem for K=3" with per-slot K_s in {1, 2, 3}:
                //     Code/JSON/Skeleton slots get K_s = 2..3 while Prose slots run Batched DFly2.1 K_s = 1!
                //   - Snaps total rows M_tot strictly to clean buckets {2*active_B, 24, 32} (<= 4 graphs -> 0 thrash!)
                if (all_slots_safe_k3 && k3_mem_hits == active_B) {
                    for (int a = 0; a < active_B; ++a) {
                        slot_drafts[a] = std::move(cand_k3[a]);
                        if (slot_drafts[a].size() > 3) slot_drafts[a].resize(3);
                        slot_mem_hits[a] = cand_hits[a];
                        slot_used_mem[a] = true;
                        total_drafts += static_cast<int32_t>(slot_drafts[a].size());
                    }
                } else if (all_slots_safe_k1) {
                    int32_t n_mem_k1 = 0;
                    for (int a = 0; a < active_B; ++a) {
                        if (!cand_k3[a].empty()) ++n_mem_k1;
                    }
                    const bool run_mixed_wide = all_slots_safe_k3 && (active_B >= 4) && (active_B <= 6) &&
                                                (k3_mem_hits >= 2) && (dfly_allowed_now || n_mem_k1 == active_B);
                    if (run_mixed_wide) {
                        // Target clean graph bucket: M_tot = 24 (if active_B <= 8 and enough hits), else 2*active_B
                        int32_t extra_budget = std::max<int32_t>(0, 24 - 2 * active_B);
                        for (int a = 0; a < active_B; ++a) {
                            if (!cand_k3[a].empty()) {
                                int32_t take = 1;
                                const int32_t avail = static_cast<int32_t>(cand_k3[a].size());
                                if (avail >= 2 && extra_budget > 0) {
                                    const int32_t add = std::min<int32_t>(std::min<int32_t>(2, avail - 1), extra_budget);
                                    take += add;
                                    extra_budget -= add;
                                }
                                slot_drafts[a].assign(cand_k3[a].begin(), cand_k3[a].begin() + take);
                                slot_mem_hits[a] = cand_hits[a];
                                slot_used_mem[a] = true;
                                total_drafts += take;
                            } else {
                                dfly_idx[n_dfly_need]  = a;
                                dfly_toks[n_dfly_need] = toks_in[a];
                                dfly_pos[n_dfly_need]  = pos_in[a];
                                dfly_slot[n_dfly_need] = slot_in[a];
                                dfly_uva[n_dfly_need]  = uva_in[a];
                                dfly_unc[n_dfly_need]  = unc_in[a];
                                ++n_dfly_need;
                            }
                        }
                        // If extra_budget wasn't fully consumed to hit exact M_tot=24, trim back cleanly to 2*active_B
                        if (extra_budget > 0) {
                            total_drafts = 0;
                            for (int a = 0; a < active_B; ++a) {
                                if (slot_used_mem[a] && slot_drafts[a].size() > 1) slot_drafts[a].resize(1);
                                total_drafts += static_cast<int32_t>(slot_drafts[a].size());
                            }
                        }
                    } else if (dfly_allowed_now || n_mem_k1 == active_B) {
                        for (int a = 0; a < active_B; ++a) {
                            if (!cand_k3[a].empty()) {
                                slot_drafts[a].push_back(cand_k3[a][0]);
                                slot_mem_hits[a] = cand_hits[a];
                                slot_used_mem[a] = true;
                                ++total_drafts;
                            } else {
                                dfly_idx[n_dfly_need]  = a;
                                dfly_toks[n_dfly_need] = toks_in[a];
                                dfly_pos[n_dfly_need]  = pos_in[a];
                                dfly_slot[n_dfly_need] = slot_in[a];
                                dfly_uva[n_dfly_need]  = uva_in[a];
                                dfly_unc[n_dfly_need]  = unc_in[a];
                                ++n_dfly_need;
                            }
                        }
                    }
                }
            }

            if (total_drafts > 0 || n_dfly_need > 0) {
                auto tb0 = std::chrono::steady_clock::now();
                if (n_dfly_need > 0) {
                    int32_t dfly_out[16];
                    propose_dfly_batch_k1_tp4(n_dfly_need, dfly_toks, dfly_pos, dfly_slot, dfly_uva,
                                              cur_vram_stride, cur_uva_stride, dfly_out, dfly_unc);
                    for (int i = 0; i < n_dfly_need; ++i) {
                        int a = dfly_idx[i];
                        slot_drafts[a].push_back(dfly_out[i]);
                        ++total_drafts;
                    }
                }

                // Pack all active slots + their variable-K drafts into M_tot <= 32!
                int32_t p_toks[32], p_pos[32], p_slot[32], p_out[32];
                uint8_t p_unc[32], p_uva[32];
                const SamplingParams* p_sps[32];
                const std::vector<int32_t>* p_hists[32];
                std::vector<int32_t> draft_hists[32];
                int32_t row_off[16];
                int32_t row_k[16];
                int32_t M_tot = 0;

                for (int a = 0; a < active_B; ++a) {
                    row_off[a] = M_tot;
                    const int32_t ka = std::min<int32_t>(static_cast<int32_t>(slot_drafts[a].size()),
                                                         std::max<int32_t>(0, 32 - M_tot - (active_B - a)));
                    row_k[a] = ka;
                    // Anchor row
                    p_toks[M_tot]  = toks_in[a];
                    p_pos[M_tot]   = pos_in[a];
                    p_slot[M_tot]  = slot_in[a];
                    p_unc[M_tot]   = unc_in[a];
                    p_uva[M_tot]   = uva_in[a];
                    p_sps[M_tot]   = sp_ptrs[a];
                    p_hists[M_tot] = hist_ptrs[a];
                    ++M_tot;

                    const bool need_hist_copy = (!sp_ptrs[a]->greedy && sp_ptrs[a]->temperature > 0.01f);
                    for (int j = 0; j < ka; ++j) {
                        p_toks[M_tot] = slot_drafts[a][j];
                        p_pos[M_tot]  = pos_in[a] + 1 + j;
                        p_slot[M_tot] = slot_in[a];
                        p_unc[M_tot]  = unc_in[a];
                        p_uva[M_tot]  = uva_in[a];
                        p_sps[M_tot]  = sp_ptrs[a];
                        if (need_hist_copy) {
                            draft_hists[M_tot] = (j == 0) ? *hist_ptrs[a] : draft_hists[M_tot - 1];
                            draft_hists[M_tot].push_back(slot_drafts[a][j]);
                            p_hists[M_tot] = &draft_hists[M_tot];
                        } else {
                            p_hists[M_tot] = hist_ptrs[a];
                        }
                        ++M_tot;
                    }
                }

                step_batch_tp4(M_tot, p_toks, p_pos, p_slot, 0.0f, 0, p_out,
                               p_unc, p_sps, p_hists, p_uva, cur_vram_stride, cur_uva_stride);
                double dt_bspec = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tb0).count();
                if (n_dfly_need > 0 && dt_bspec > 2.0 && dt_bspec < 250.0) {
                    bspec_ms_ema[active_B] = bspec_seen[active_B]
                        ? (0.85 * bspec_ms_ema[active_B] + 0.15 * dt_bspec) : dt_bspec;
                    bspec_seen[active_B] = true;
                }

                int32_t win_rows[16], win_slots[16], n_commit = 0;
                int32_t n_dfly_acc = 0;
                for (int a = 0; a < active_B; ++a) {
                    auto& sl = slots[active_slots[a]];
                    const auto& rsp = sl.req->sp;
                    const int32_t r0 = row_off[a];
                    const int32_t ka = row_k[a];
                    int32_t accepted = 0;
                    bool done_now = false;
                    std::vector<int32_t> newly_acc;
                    while (accepted < ka &&
                           p_out[r0 + accepted] == slot_drafts[a][accepted] &&
                           slot_drafts[a][accepted] != cfg_.eos_token_id &&
                           static_cast<int32_t>(sl.gen.size()) < rsp.max_new_tokens &&
                           sl.cur_pos < cur_uva_stride - 1) {
                        const int32_t tok = slot_drafts[a][accepted];
                        ++accepted;
                        sl.gen.push_back(tok);
                        sl.hist.push_back(tok);
                        newly_acc.push_back(tok);
                        ++sl.cur_pos;
                        if (sl.req->on_token && !sl.req->on_token(tok)) {
                            finish_slot(sl, Status::OK(), true, false, false);
                            done_now = true;
                            break;
                        }
                        if (sl.max_stop_len > 0 && !sl.in_thinking) {
                            sl.stop_tail += tokenizer_.decode_token(tok);
                            for (const auto& ss : rsp.stop_sequences) {
                                if (!ss.empty() && sl.stop_tail.find(ss) != std::string::npos) {
                                    finish_slot(sl, Status::OK(), true, false, false);
                                    done_now = true;
                                    break;
                                }
                            }
                            if (done_now) break;
                            if (sl.stop_tail.size() > sl.max_stop_len + 64) {
                                sl.stop_tail.erase(0, sl.stop_tail.size() - (sl.max_stop_len + 32));
                            }
                        }
                        if (sl.in_thinking) {
                            ++sl.think_toks;
                            if (!think_end_toks_.empty() && tok == think_end_toks_[0]) {
                                sl.in_thinking = false;
                                sl.eff_sp.enable_thinking = false;
                                sl.phase_tok_start = sl.gen.size();
                            }
                        }
                        const bool loop_now = rsp.loop_guard && detect_repetition_loop(sl.gen, sl.in_thinking, sl.phase_tok_start, &tokenizer_);
                        if (sl.in_thinking && (should_close_think_slot(sl, tok) || loop_now) && !think_end_toks_.empty()) {
                            sl.inject_think_end_next = true;
                            sl.in_thinking = false;
                            sl.eff_sp.enable_thinking = false;
                            sl.thinking_forced_closed = true;
                            sl.phase_tok_start = sl.gen.size();
                            thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
                            if (loop_now) {
                                sl.thinking_loop_broken = true;
                                loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
                            }
                            break;
                        } else if (!sl.in_thinking && loop_now) {
                            loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
                            finish_slot(sl, Status::OK(), false, false, true);
                            done_now = true;
                            break;
                        }
                    }
                    if (slot_used_mem[a] && sl.spec_mem) {
                        sl.spec_mem->observe_feedback(slot_mem_hits[a], accepted > 0);
                    } else if (!slot_used_mem[a] && ka > 0 && accepted > 0) {
                        ++n_dfly_acc;
                    }
                    if (!done_now) {
                        if (!newly_acc.empty() && sl.spec_mem) sl.spec_mem->append_accepted(newly_acc);
                        const int32_t next_t = p_out[r0 + accepted];
                        sl.cur_tok = (sl.inject_think_end_next && !think_end_toks_.empty()) ? think_end_toks_[0] : next_t;
                        if (sl.inject_think_end_next) sl.inject_think_end_next = false;
                        win_rows[n_commit]  = r0 + accepted;
                        win_slots[n_commit] = slot_in[a];
                        ++n_commit;
                    }
                }
                if (dfly_[0].loaded && spec_[0].batch_anchor_h) {
                    commit_batch_anchor_h_tp4(n_commit, win_rows, win_slots);
                    for (int ci = 0; ci < n_commit; ++ci) slots[win_slots[ci]].anchor_h_ready = true;
                }
                if (n_dfly_need > 0) {
                    const double step_acc = static_cast<double>(n_dfly_acc) / std::max(1, n_dfly_need);
                    bspec_acc_ema = (bspec_burst_steps < 2) ? (0.50 * bspec_acc_ema + 0.50 * step_acc)
                                                            : (0.78 * bspec_acc_ema + 0.22 * step_acc);
                    ++bspec_burst_steps;
                    // True measured break-even ratio (never artificially capped below actual M_tot/B overhead!)
                    const double meas_ratio = (bspec_ms_ema[active_B] / std::max(nospec_ms_ema[active_B], 5.0)) - 1.0;
                    const double break_even = std::min(0.72, std::max(0.24, meas_ratio));
                    if (bspec_burst_steps >= 3 && bspec_acc_ema < break_even && step_acc < break_even) {
                        bspec_cooldown = (active_B >= 12 || (pcie_only_ && active_B >= 4)) ? 16 : 8;
                    }
                }
            } else {
                auto tn0 = std::chrono::steady_clock::now();
                step_batch_tp4(active_B, toks_in, pos_in, slot_in, 0.0f, 0, toks_out,
                               unc_in, sp_ptrs, hist_ptrs, uva_in, cur_vram_stride, cur_uva_stride);
                if (active_B >= 1 && active_B <= 16) {
                    double dt_nospec = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tn0).count();
                    if (dt_nospec > 2.0 && dt_nospec < 250.0) {
                        nospec_ms_ema[active_B] = nospec_seen[active_B]
                            ? (0.85 * nospec_ms_ema[active_B] + 0.15 * dt_nospec) : dt_nospec;
                        nospec_seen[active_B] = true;
                    }
                }
                int32_t win_rows[16];
                for (int a = 0; a < active_B; ++a) {
                    auto& sl = slots[active_slots[a]];
                    if (sl.inject_think_end_next && !think_end_toks_.empty()) {
                        sl.cur_tok = think_end_toks_[0];
                        sl.inject_think_end_next = false;
                    } else {
                        sl.cur_tok = toks_out[a];
                    }
                    win_rows[a] = a;
                }
                if (dfly_[0].loaded && spec_[0].batch_anchor_h && active_B <= 6) {
                    commit_batch_anchor_h_tp4(active_B, win_rows, slot_in);
                    for (int a = 0; a < active_B; ++a) slots[slot_in[a]].anchor_h_ready = true;
                }
            }
        }
    }
}

Status Hy41Tp4Runner::generate_concurrent(const std::string& prompt,
                                          const SamplingParams& sp,
                                          const AdapterManager& adapters,
                                          const AdapterSelection& active_adapters,
                                          std::string& out_text,
                                          double* out_tok_per_sec,
                                          bool use_cuda_graph,
                                          bool use_speculative,
                                          int32_t uncensor_override,
                                          const TokenStreamCallback& on_token,
                                          GenerateOutcome* out_outcome) {
    auto req = std::make_shared<PendingHttpReq>();
    req->prompt = prompt;
    req->sp = sp;
    req->adapters = &adapters;
    req->sel = active_adapters;
    req->use_cuda_graph = use_cuda_graph;
    req->use_speculative = use_speculative;
    req->uncensor_override = uncensor_override;
    req->on_token = on_token;
    req->enqueue_tp = std::chrono::steady_clock::now();
    auto fut = req->prom.get_future();

    {
        std::unique_lock<std::mutex> lk(req_mu_);
        pending_reqs_.push_back(req);
        waiting_requests_telemetry_.store(static_cast<int32_t>(pending_reqs_.size()), std::memory_order_relaxed);
        if (!sched_started_) {
            sched_started_ = true;
            sched_thread_ = std::thread([this]() {
                while (true) {
                    {
                        std::unique_lock<std::mutex> slk(req_mu_);
                        req_cv_.wait(slk, [&]() {
                            return destroying_.load(std::memory_order_acquire) ||
                                   (!engine_busy_ && !pending_reqs_.empty());
                        });
                        if (destroying_.load(std::memory_order_acquire) && pending_reqs_.empty()) break;
                        if (engine_busy_ || pending_reqs_.empty()) continue;
                        engine_busy_ = true;
                    }
                    run_continuous_scheduler();
                }
            });
        }
        req_cv_.notify_all();
    }

    auto [st, txt, tps, oc] = fut.get();
    out_text = std::move(txt);
    if (out_tok_per_sec) *out_tok_per_sec = tps;
    if (out_outcome) *out_outcome = oc;
    return st;
}


} // namespace huateng
