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

void Hy41Tp4Runner::record_decode_layer_on_rank(int32_t r, int32_t l,
                                                const AdapterManager* adapters,
                                                const AdapterSelection* active_adapters,
                                                bool record_profile_events) {
    auto& buf = scratch_[r];
    auto stream = streams_[r];
    const int32_t* d_pos = &d_step_ptr_[r]->pos;
    const float attn_scale = 1.0f / std::sqrt(256.0f);
    const bool has_adp = adapters && active_adapters && !active_adapters->empty();
    const uint8_t* slab_base = shards_[r][l].expert_slab_ptr;
    const size_t bytes_per_shard = expert_bytes_per_shard_;
    const int32_t inter_local = moe_inter_loc_;

    const auto& w = shards_[r][l];
    const int32_t H_loc = w.local_heads;
    const float rope_theta = (w.attn_type == LayerAttnType::DSA_MLA)
        ? cfg_.rope_theta_dsa : cfg_.rope_theta_swa;
    auto& kv = kv_caches_[r]->layer(l);
    const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);

    const bool prof_this = record_profile_events && (r == 0);
    if (prof_this) cudaEventRecord(ev_t0_, stream);
    auto& sp = spec_[r];
    const int32_t D = cfg_.hidden_size;

    // Native Zero-VRAM-Table 63.5B Engram Residual Injection (layers 1, 11, 21, 31 — before attn_hc!)
    if (w.engram.loaded) {
        apply_engram_on_rank(r, l, 1, buf.streams_4xD,
                             d_engram_small_[r]->emb[w.engram.engram_idx][0],
                             d_engram_small_[r]->mask, false);
    }

        // --- ATTENTION SUBLAYER (NVLink 2-Way Split OR PCIe-Only Replicated Q_a+KV_a!) ---
        const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
        const int32_t qa_rows   = pcie_only_ ? 1024 : 512;
        const int32_t kva_rows  = pcie_only_ ? 576  : 288;
        const bool uva_dsa = (use_uva_kv_ && !is_swa && kv.kv_latent_uva_dev != nullptr);
        const bool run_dsa_idx = (uva_dsa && w.dsa_idx.loaded && kv.indexer_k_uva_dev && d_dsa_idx_scratch_[r]);
        if (!has_adp) {
            cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
                buf.streams_4xD, w.hc_attn_fn_f16, w.hc_attn_base, w.hc_attn_scale,
                w.input_layernorm, buf.h_post_4, run_dsa_idx ? buf.normed_fp16 : nullptr,
                sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
                1, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            cuda_ops::launch_sm75_dp4a_qkv_a_smallM(
                w.q_a_proj_i8, w.q_a_scales, w.kv_a_proj_i8, w.kv_a_scales,
                sp.x_i8_MK, sp.x_sc_M, buf.q_a_fp32, buf.kv_a_fp32, 1, qa_rows, kva_rows, D, stream,
                pair_half * 512, 1024, pair_half * 288, 576);
            int8_t* qa_i8 = reinterpret_cast<int8_t*>(sp.concat_M6144);
            float*  qa_sc = sp.lc_down_fp32;
            comm_.nvlink_allgather_pair_fp32_qa_norm_quant(
                r, buf.q_a_fp32, 512, buf.kv_a_fp32, 288,
                w.q_a_layernorm, qa_i8, qa_sc, 1, cfg_.rms_norm_eps, stream);
            if (run_dsa_idx) {
                cuda_ops::launch_rmsnorm_fp32_to_fp16(
                    buf.q_a_fp32, w.q_a_layernorm, buf.q_a_fp16, 1024, cfg_.rms_norm_eps, stream);
            }
            cuda_ops::launch_sm75_dp4a_gemm_smallM(
                w.q_b_proj_i8, w.q_b_scales, qa_i8, qa_sc, nullptr, buf.q_buf, 1, H_loc * 256, 1024, 1, false, stream);
        } else {
            cuda_ops::launch_batched_ihc_pre_rmsnorm_fast(
                buf.streams_4xD, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale,
                w.input_layernorm, buf.h_post_4, buf.normed_fp16, sp.ihc_partials,
                1, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            cuda_ops::launch_sm75_cert_int8_gemv(w.q_a_proj_i8, w.q_a_scales, buf.normed_fp16, buf.q_a_fp32 + pair_half * 512, qa_rows, D, stream);
            cuda_ops::launch_sm75_cert_int8_gemv(w.kv_a_proj_i8, w.kv_a_scales, buf.normed_fp16, buf.kv_a_fp32 + pair_half * 288, kva_rows, D, stream);
            comm_.nvlink_allgather_pair_fp32(r, buf.q_a_fp32, 512, buf.kv_a_fp32, 288, 1, stream);
            adapters->apply_lora_hooks(*active_adapters, l, LoraTarget::Q_A_PROJ, buf.normed_fp16, buf.q_a_fp32, buf.lora_rank_scratch, stream);
            cuda_ops::launch_rmsnorm_fp32_to_fp16(buf.q_a_fp32, w.q_a_layernorm, buf.q_a_fp16, 1024, cfg_.rms_norm_eps, stream);
            cuda_ops::launch_sm75_cert_int8_gemv_fp16(w.q_b_proj_i8, w.q_b_scales, buf.q_a_fp16, buf.q_buf, H_loc * 256, 1024, stream);
            adapters->apply_lora_hooks(*active_adapters, l, LoraTarget::KV_A_PROJ, buf.normed_fp16, buf.kv_a_fp32, buf.lora_rank_scratch, stream);
        }

        half* kv_active_ptr = static_cast<half*>(uva_dsa ? kv.kv_latent_uva_dev : kv.kv_latent_vram);
        const int32_t kv_active_cap = uva_dsa ? kv.uva_max_tokens : kv.max_tokens;

        cuda_ops::launch_fused_kv_norm_mrope_store(
            buf.kv_a_fp32, w.kv_a_layernorm, buf.q_buf, H_loc,
            kv_active_ptr, d_pos, kv_active_cap, is_swa,
            rope_theta, cfg_.rms_norm_eps, stream, &d_step_ptr_[r]->rope_delta,
            uva_dsa ? nullptr : &d_step_ptr_[r]->hot_kv_i8);

        if (run_dsa_idx) {
            // Note: run_dsa_idx is only active in eager Tier-2 UVA mode (h_step_->pos is live on host!)
            const int32_t cur_pos = h_step_->pos;
            cuda_ops::launch_dsa_indexer_update_groups(
                w.dsa_idx, buf.normed_fp16, static_cast<half*>(kv.indexer_k_uva_dev),
                w.dsa_k_ring_4x128, d_dsa_idx_scratch_[r],
                1, cur_pos, kv.uva_max_tokens / 4, cfg_.rms_norm_eps, stream);
            cuda_ops::launch_dsa_indexer_select_topk2048(
                w.dsa_idx, buf.normed_fp16, buf.q_a_fp16,
                static_cast<const half*>(kv.indexer_k_uva_dev),
                static_cast<int32_t*>(kv.topk_indices_vram), kv.d_num_sparse,
                d_dsa_idx_scratch_[r], cur_pos + 1, kv.uva_max_tokens / 4, stream);
        }

        // Unified Absorbed MLA Decode: shares the exact same Split-K + Fused Linear_Gate kernels as M=2..8!
        const bool fuse_lg = (!has_adp && w.linear_gate_i8 != nullptr);
        if (!uva_dsa && !has_adp && sp.mla_split_co && sp.mla_split_ml) {
            cuda_ops::launch_sm75_mla_verify_smallM_indirect(
                buf.q_buf, w.w_knope_T_i8, w.w_knope_T_scales, w.w_v_i8, w.w_v_scales, kv_active_ptr, nullptr,
                w.learnable_sink, buf.q_lat_buf, buf.c_out_buf, buf.attn_out,
                1, H_loc, d_pos, kv_active_cap, is_swa, cfg_.sliding_window, attn_scale, stream,
                nullptr, nullptr, nullptr, &d_step_ptr_[r]->hot_kv_i8,
                fuse_lg ? w.linear_gate_i8 : nullptr,
                fuse_lg ? w.linear_gate_scales : nullptr,
                fuse_lg ? sp.x_i8_MK : nullptr,
                fuse_lg ? sp.x_sc_M : nullptr,
                fuse_lg ? D : 0,
                sp.mla_split_co, sp.mla_split_ml);
        } else {
            cuda_ops::launch_sm75_mla_absorbed_decode_fast(
                buf.q_buf, w.w_knope_T_i8, w.w_knope_T_scales, w.w_v_i8, w.w_v_scales, kv_active_ptr,
                run_dsa_idx ? static_cast<const int32_t*>(kv.topk_indices_vram) : nullptr,
                w.learnable_sink, buf.q_lat_buf, buf.c_out_buf, buf.attn_out,
                H_loc, d_pos, kv_active_cap, attn_scale, stream,
                run_dsa_idx ? kv.d_num_sparse : nullptr,
                uva_dsa ? nullptr : &d_step_ptr_[r]->hot_kv_i8,
                fuse_lg ? w.linear_gate_i8 : nullptr,
                fuse_lg ? w.linear_gate_scales : nullptr,
                fuse_lg ? sp.x_i8_MK : nullptr,
                fuse_lg ? sp.x_sc_M : nullptr,
                fuse_lg ? D : 0);
        }

        if (!has_adp) {
            cuda_ops::launch_quant_fp16_to_i8_smallM(buf.attn_out, sp.x_i8_MK, sp.x_sc_M, 1, H_loc * 256, stream);
            cuda_ops::launch_sm75_dp4a_gemm_smallM(
                w.o_proj_i8, w.o_proj_scales, sp.x_i8_MK, sp.x_sc_M, buf.branch_out_fp32, nullptr,
                1, D, H_loc * 256, 0, false, stream);
        } else {
            if (w.linear_gate_i8) {
                cuda_ops::launch_sm75_cert_int8_sigmoid_gate_mul(
                    w.linear_gate_i8, w.linear_gate_scales, buf.normed_fp16, buf.attn_out, H_loc * 256, D, stream);
            }
            cuda_ops::launch_sm75_cert_int8_gemv(
                w.o_proj_i8, w.o_proj_scales, buf.attn_out, buf.branch_out_fp32, D, H_loc * 256, stream);
        }

        if (prof_this) cudaEventRecord(ev_t1_, stream);
        // AllReduce + Fused Linear Rank-2 Uncensor + Post-RMSNorm + iHC + Co-Launched L2 Prefetch!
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
            unc_attn.u_2D      = d_unc_u_attn_[r] + uoff;
            unc_attn.v_2D      = d_unc_v_attn_[r] + uoff;
            unc_attn.scale     = h_unc_scales_[l][0];
            unc_attn.d_enabled = d_uncensor_enabled_[r];
            unc_attn_ptr       = &unc_attn;
        }
        comm_.allreduce_fp16_fused_rmsnorm_ihc(
            r, buf.branch_out_fp32, buf.streams_4xD, buf.h_post_4, w.post_proj_norm,
            1, D, cfg_.rms_norm_eps, stream, &pf_attn, unc_attn_ptr);
        if (prof_this) cudaEventRecord(ev_t2_, stream);

        // --- MLP SUBLAYER (FP16 hc_fn + Fused Router/RDN/SharedGU + Fused AG+TopK!) ---
        if (!w.is_moe) {
            cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
                buf.streams_4xD, w.hc_mlp_fn_f16, w.hc_mlp_base, w.hc_mlp_scale,
                w.post_attention_layernorm, buf.h_post_4, nullptr, sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
                1, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            const int32_t dense_loc = dense_inter_loc_;
            cuda_ops::launch_sm75_dp4a_gate_up_swiglu_smallM(
                w.dense_gate_i8, w.dense_gate_scales, w.dense_up_i8, w.dense_up_scales,
                sp.x_i8_MK, sp.x_sc_M, buf.mlp_mid, 1, dense_loc, D, cfg_.swiglu_limit, stream);
            cuda_ops::launch_quant_fp16_to_i8_smallM(buf.mlp_mid, sp.x_i8_MK, sp.x_sc_M, 1, dense_loc, stream);
            cuda_ops::launch_sm75_dp4a_gemm_smallM(
                w.dense_down_i8, w.dense_down_scales, sp.x_i8_MK, sp.x_sc_M, buf.branch_out_fp32, nullptr,
                1, D, dense_loc, 0, false, stream);

            if (prof_this) cudaEventRecord(ev_t3_, stream);
            Tp4Communicator::L2PrefetchHints pf_mlp{};
            if (l + 1 < cfg_.num_hidden_layers) {
                const auto& nw = shards_[r][l + 1];
                pf_mlp.ptr[0] = nw.q_a_proj_i8;  pf_mlp.bytes[0] = 512ULL * D;
                pf_mlp.ptr[1] = nw.kv_a_proj_i8; pf_mlp.bytes[1] = 288ULL * D;
                pf_mlp.ptr[2] = nw.q_b_proj_i8;  pf_mlp.bytes[2] = 2ULL * 1024 * 1024;
            }
            comm_.allreduce_fp16_fused_rmsnorm_ihc(
                r, buf.branch_out_fp32, buf.streams_4xD, buf.h_post_4, w.post_fc2_norm,
                1, D, cfg_.rms_norm_eps, stream, &pf_mlp);
            if (prof_this) cudaEventRecord(ev_t4_, stream);
        } else {
            const int32_t rtr_rows = pcie_only_ ? cfg_.n_routed_experts : (cfg_.n_routed_experts / 2);
            const int32_t rdn_rows = pcie_only_ ? cfg_.routed_expert_hidden_size : (cfg_.routed_expert_hidden_size / 2);
            const int32_t rup_rows = pcie_only_ ? D : (D / 2);
            if (!has_adp) {
                cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
                    buf.streams_4xD, w.hc_mlp_fn_f16, w.hc_mlp_base, w.hc_mlp_scale,
                    w.post_attention_layernorm, buf.h_post_4, buf.normed_fp16, sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
                    1, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                // NVLink 2-Way Split OR PCIe-Only Full Replicated Router + Routed_Down + Shared_Gate/Up!
                cuda_ops::launch_sm75_dp4a_moe_pre_fused_smallM(
                    w.router_weight_fp16, buf.normed_fp16,
                    w.routed_down_i8, w.routed_down_scales,
                    w.shared_gate_i8, w.shared_gate_scales,
                    w.shared_up_i8, w.shared_up_scales,
                    sp.x_i8_MK, sp.x_sc_M, buf.router_logits, buf.latent_in, buf.mlp_mid,
                    1, rtr_rows, rdn_rows, inter_local, D, cfg_.swiglu_limit, stream,
                    pair_half * (cfg_.n_routed_experts / 2), cfg_.n_routed_experts,
                    pair_half * (cfg_.routed_expert_hidden_size / 2), cfg_.routed_expert_hidden_size);
                comm_.nvlink_allgather_fp32_fp16_router_topk(
                    r, buf.router_logits, cfg_.n_routed_experts / 2,
                    buf.latent_in, cfg_.routed_expert_hidden_size / 2,
                    w.router_bias, buf.topk_ids, buf.topk_weights,
                    1, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);

                // Zero-Atomic Zero-Memset W4A8 __dp4a Intra-Expert TP=N Routed MoE!
                cuda_ops::launch_sm75_tp4_moe_m1_w4a8(
                    slab_base, bytes_per_shard, w.layer_slot_offset, buf.topk_ids, buf.topk_weights,
                    buf.latent_in, buf.latent_partial, sp.moe_ws,
                    cfg_.num_experts_per_tok, cfg_.routed_expert_hidden_size, inter_local, cfg_.swiglu_limit, stream,
                    w.expert_ptrs, w.expert_touched);

                // Fused NVLink Pair-Reduce (or Local-Only on PCIe) + Dual Quant + Linear FFN Rank-2 Uncensor
                int8_t* a_i8 = sp.x_i8_MK;
                int8_t* b_i8 = sp.x_i8_MK + ((inter_local + 255) & ~255);
                float*  a_sc = sp.x_sc_M;
                float*  b_sc = sp.x_sc_M + 32;
                const bool fast_sdn_unc = uncensor_loaded_ && d_unc_q_ffn_[r] &&
                                          (h_unc_scales_[l][1] != 0.0f) && (h_unc_scales_[l][2] == 0.0f);
                const bool slow_dual_unc = uncensor_loaded_ && !fast_sdn_unc &&
                                           (h_unc_scales_[l][1] != 0.0f || h_unc_scales_[l][2] != 0.0f);
                const size_t qoff = static_cast<size_t>(l) * 2 * static_cast<size_t>(inter_local);
                comm_.nvlink_pair_allreduce_dual_quant_unc_alpha(
                    r, buf.mlp_mid, a_i8, a_sc, inter_local,
                    buf.latent_partial, b_i8, b_sc, cfg_.routed_expert_hidden_size, 1,
                    fast_sdn_unc ? (d_unc_q_ffn_[r] + qoff) : nullptr,
                    fast_sdn_unc ? sp.unc_alpha_M2 : nullptr, stream);
                const size_t uoff = static_cast<size_t>(l) * 2 * D;
                cuda_ops::launch_sm75_dp4a_shared_routed_up_fused_smallM(
                    w.shared_down_i8, w.shared_down_scales, a_i8, a_sc, inter_local,
                    w.routed_up_i8, w.routed_up_scales, b_i8, b_sc, cfg_.routed_expert_hidden_size,
                    buf.branch_out_fp32, 1, D, stream, pair_half * (D / 2), rup_rows,
                    slow_dual_unc ? sp.rup_scratch_MD : nullptr,
                    fast_sdn_unc ? sp.unc_alpha_M2 : nullptr,
                    fast_sdn_unc ? (d_unc_u_ffn_[r] + uoff) : nullptr,
                    fast_sdn_unc ? h_unc_scales_[l][1] : 0.0f,
                    fast_sdn_unc ? d_uncensor_enabled_[r] : nullptr);
                if (slow_dual_unc) {
                    cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp32(
                        buf.branch_out_fp32, sp.rup_scratch_MD,
                        d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                        h_unc_scales_[l][1], h_unc_scales_[l][2],
                        pair_half * (D / 2), rup_rows, 1, D, d_uncensor_enabled_[r], stream);
                }
            } else {
                cuda_ops::launch_batched_ihc_pre_rmsnorm_fast(
                    buf.streams_4xD, w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale,
                    w.post_attention_layernorm, buf.h_post_4, buf.normed_fp16, sp.ihc_partials,
                    1, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                cuda_ops::launch_sm75_fp16_gemv(w.router_weight_fp16, buf.normed_fp16,
                                                buf.router_logits + pair_half * (cfg_.n_routed_experts / 2),
                                                rtr_rows, D, 1.0f, false, stream);
                cuda_ops::launch_sm75_cert_int8_gemv(w.routed_down_i8, w.routed_down_scales, buf.normed_fp16,
                                                     buf.latent_partial + pair_half * (cfg_.routed_expert_hidden_size / 2),
                                                     rdn_rows, D, stream);
                comm_.nvlink_allgather_pair_fp32(r, buf.router_logits, cfg_.n_routed_experts / 2,
                                                 buf.latent_partial, cfg_.routed_expert_hidden_size / 2, 1, stream);
                cuda_ops::launch_sigmoid_topk_router(
                    buf.router_logits, w.router_bias, buf.topk_ids, buf.topk_weights,
                    cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
                adapters->apply_lora_hooks(*active_adapters, l, LoraTarget::ROUTED_DOWN_PROJ, buf.normed_fp16, buf.latent_partial, buf.lora_rank_scratch, stream);
                cuda_ops::launch_fp32_to_fp16(buf.latent_partial, buf.latent_in, cfg_.routed_expert_hidden_size, stream);
                cuda_ops::launch_sm75_tp4_latent_moe_int4(
                    slab_base, bytes_per_shard, w.layer_slot_offset, buf.topk_ids, buf.topk_weights,
                    buf.latent_in, buf.mid_batched_16xI, buf.latent_partial,
                    cfg_.routed_expert_hidden_size, inter_local,
                    cfg_.num_experts_per_tok, cfg_.swiglu_limit, stream,
                    w.expert_ptrs);
                comm_.nvlink_pair_allreduce_fp32(r, buf.latent_partial, cfg_.routed_expert_hidden_size, stream);
                cuda_ops::launch_sm75_cert_int8_gate_up_swiglu_smallM(
                    w.shared_gate_i8, w.shared_gate_scales, w.shared_up_i8, w.shared_up_scales,
                    buf.normed_fp16, buf.mlp_mid, 1, inter_local, D, cfg_.swiglu_limit, stream);
                cuda_ops::launch_sm75_cert_int8_gemv(w.shared_down_i8, w.shared_down_scales, buf.mlp_mid, buf.branch_out_fp32, D, inter_local, stream);
                if (uncensor_loaded_ && (h_unc_scales_[l][1] != 0.0f || h_unc_scales_[l][2] != 0.0f)) {
                    const size_t uoff = static_cast<size_t>(l) * 2 * D;
                    cuda_ops::launch_sm75_cert_int8_fp32x_gemv(
                        w.routed_up_i8, w.routed_up_scales, buf.latent_partial, sp.rup_scratch_MD + pair_half * (D / 2),
                        rup_rows, cfg_.routed_expert_hidden_size, 1.0f, false, stream);
                    cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp32(
                        buf.branch_out_fp32, sp.rup_scratch_MD,
                        d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                        h_unc_scales_[l][1], h_unc_scales_[l][2],
                        pair_half * (D / 2), rup_rows, 1, D, d_uncensor_enabled_[r], stream);
                } else {
                    cuda_ops::launch_sm75_cert_int8_fp32x_gemv(
                        w.routed_up_i8, w.routed_up_scales, buf.latent_partial, buf.branch_out_fp32 + pair_half * (D / 2),
                        rup_rows, cfg_.routed_expert_hidden_size, 1.0f, true, stream);
                }
            }

            if (prof_this) cudaEventRecord(ev_t3_, stream);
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
                r, buf.branch_out_fp32, buf.streams_4xD, buf.h_post_4, w.combine_output_norm,
                1, D, cfg_.rms_norm_eps, stream, &pf_mlp);
            if (prof_this) cudaEventRecord(ev_t4_, stream);
            if (has_adp) {
                for (int s = 0; s < 4; ++s) {
                    adapters->apply_steering_hooks(*active_adapters, l,
                        buf.streams_4xD + static_cast<size_t>(s) * D, D, stream);
                }
            }
        }

        if (prof_this) {
            cudaStreamSynchronize(stream);
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            cudaEventElapsedTime(&d0, ev_t0_, ev_t1_);
            cudaEventElapsedTime(&d1, ev_t1_, ev_t2_);
            cudaEventElapsedTime(&d2, ev_t2_, ev_t3_);
            cudaEventElapsedTime(&d3, ev_t3_, ev_t4_);
            prof_.attn_ms    += d0;
            prof_.ar_attn_ms += d1;
            prof_.mlp_ms     += d2;
            prof_.ar_mlp_ms  += d3;
        }
}

void Hy41Tp4Runner::record_decode_head_on_rank(int32_t r, bool include_argmax, bool record_profile_events, bool export_top64) {
    auto& buf = scratch_[r];
    auto stream = streams_[r];
    // 3. Final hc_head collapse -> final_norm -> TP=4 Sharded Cert-INT8 LM Head (30,208 rows/GPU!)
    if (record_profile_events && r == 0) cudaEventRecord(ev_t0_, stream);
    // Unified single-launch hc_head + final_norm (1 kernel instead of 2, bit-identical to M=2..8!)
    cuda_ops::launch_batched_hc_head_and_final_norm(
        buf.streams_4xD, d_hc_head_fn_[r], d_hc_head_base_[r], d_hc_head_scale_[r],
        d_final_norm_[r], buf.hidden_fp32, buf.normed_fp16,
        1, cfg_.hidden_size, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
    // Keep post-norm target hidden updated for DFly2.1 handoff (6 KB D2D < 0.1 us!)
    if (spec_[r].target_postnorm_last) {
        cudaMemcpyAsync(spec_[r].target_postnorm_last, buf.normed_fp16,
                        static_cast<size_t>(cfg_.hidden_size) * sizeof(half),
                        cudaMemcpyDeviceToDevice, stream);
    }
    if (export_top64) {
        // TP=N 1-Pass GPU T>0 Top-64 exact FP16 export (512 B/rank directly to zero-copy pinned RAM!)
        cuda_ops::launch_sm75_headscreen_0ulp_smallM(
            d_lm_head_i4_[r], d_lm_head_i4_s_[r], d_lm_head_fp16_[r],
            buf.normed_fp16, buf.local_logits, spec_[r].moe_ws,
            1, vocab_cnt_[r], vocab_off_[r], cfg_.hidden_size,
            nullptr, nullptr, nullptr, spec_[r].d_max_val, spec_[r].d_max_idx, stream,
            d_step_ptr_[r]->top64_val[r], d_step_ptr_[r]->top64_idx[r]);
    } else if (include_argmax) {
        // Two-Stage 0-ULP HeadScreen LM Head
        cuda_ops::launch_sm75_headscreen_0ulp_smallM(
            d_lm_head_i4_[r], d_lm_head_i4_s_[r], d_lm_head_fp16_[r],
            buf.normed_fp16, buf.local_logits, spec_[r].moe_ws,
            1, vocab_cnt_[r], vocab_off_[r], cfg_.hidden_size,
            nullptr, nullptr, nullptr, spec_[r].d_max_val, spec_[r].d_max_idx, stream);
        comm_.distributed_argmax_scalar(r, spec_[r].d_max_val, spec_[r].d_max_idx,
                                        &d_step_ptr_[r]->next_token_out, stream);
    } else {
        // Exact 0-ULP FP16 full-vocab logits for T > 0 host sampling!
        cuda_ops::launch_sm75_fp16_gemv(
            d_lm_head_fp16_[r], buf.normed_fp16, buf.local_logits,
            vocab_cnt_[r], cfg_.hidden_size, 1.0f, false, stream);
    }
    if (record_profile_events && r == 0) {
        cudaEventRecord(ev_t1_, stream);
        cudaStreamSynchronize(stream);
        float dlm = 0;
        cudaEventElapsedTime(&dlm, ev_t0_, ev_t1_);
        prof_.lm_head_ms += dlm;
        prof_.samples += 1;
    }
}

void Hy41Tp4Runner::record_decode_step_on_rank(int32_t r, bool include_argmax,
                                               const AdapterManager* adapters,
                                               const AdapterSelection* active_adapters,
                                               bool record_profile_events,
                                               bool export_top64) {
    cuda_ops::launch_embed_lookup_to_ihc4_indirect(
        d_embed_ptr_[r], &d_step_ptr_[r]->token_id, scratch_[r].streams_4xD, cfg_.hidden_size, streams_[r]);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        record_decode_layer_on_rank(r, l, adapters, active_adapters, record_profile_events);
    }
    record_decode_head_on_rank(r, include_argmax, record_profile_events, export_top64);
}

Status Hy41Tp4Runner::capture_decode_graphs() {
    if (graphs_captured_) return Status::OK();
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamSynchronize(streams_[r]);
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaError_t err = cudaStreamBeginCapture(streams_[r], cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) {
            return Status::Error(std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(err));
        }
        record_decode_step_on_rank(r, /*include_argmax=*/true, nullptr, nullptr, false, false);
        err = cudaStreamEndCapture(streams_[r], &graphs_[r]);
        if (err != cudaSuccess) {
            return Status::Error(std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(err));
        }
        err = cudaGraphInstantiate(&graph_execs_[r], graphs_[r], nullptr, nullptr, 0);
        if (err != cudaSuccess) {
            return Status::Error(std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(err));
        }
    }
    graphs_captured_ = true;
    return Status::OK();
}

Status Hy41Tp4Runner::capture_decode_top64_graphs() {
    if (top64_graphs_captured_) return Status::OK();
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamSynchronize(streams_[r]);
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaError_t err = cudaStreamBeginCapture(streams_[r], cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        record_decode_step_on_rank(r, /*include_argmax=*/false, nullptr, nullptr, false, /*export_top64=*/true);
        err = cudaStreamEndCapture(streams_[r], &top64_graphs_[r]);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        err = cudaGraphInstantiate(&top64_graph_execs_[r], top64_graphs_[r], nullptr, nullptr, 0);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
    }
    top64_graphs_captured_ = true;
    return Status::OK();
}

int32_t Hy41Tp4Runner::run_single_token_top64(int32_t token_id, int32_t pos,
                                              TokenSampler& sampler,
                                              const std::vector<int32_t>& history,
                                              const SamplingParams& sp) {
    prepare_engram_single(token_id, pos);
    h_step_->token_id = token_id;
    h_step_->pos = pos;
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // Only capture Top-64 Static CUDA Graphs in Tier-1 VRAM mode (never bake UVA pointers into graphs).
    if (!use_uva_kv_ && !top64_graphs_captured_) {
        auto st = capture_decode_top64_graphs();
        if (!st) {
            std::fprintf(stderr, "[HuaTeng] Top-64 graph capture warn: %s\n", st.message.c_str());
        }
    }
    if (top64_graphs_captured_ && !use_uva_kv_) {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(top64_graph_execs_[r], streams_[r]), "top64_graph_launch", r);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "top64_graph_sync", r);
        }
    } else {
        // Layer-interleaved enqueue across all 4 GPUs prevents pushbuffer deadlock on 16K-64K UVA T>0!
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cuda_ops::launch_embed_lookup_to_ihc4_indirect(
                d_embed_ptr_[r], &d_step_ptr_[r]->token_id, scratch_[r].streams_4xD, cfg_.hidden_size, streams_[r]);
        }
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                record_decode_layer_on_rank(r, l, nullptr, nullptr, false);
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            record_decode_head_on_rank(r, false, false, true);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "top64_eager_sync", r);
        }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    promote_hot_experts_lru(4);

    std::pair<float, int32_t> cands[256];
    int n_c = 0;
    for (int r = 0; r < num_ranks_; ++r) {
        for (int j = 0; j < 64; ++j) {
            cands[n_c++] = {h_step_->top64_val[r][j], h_step_->top64_idx[r][j]};
        }
    }
    (void)sampler;
    return TokenSampler::sample_top256_coupled_gumbel(cands, n_c, history, sp, pos);
}

// Two-Tier Static CUDA Graph JSON-Schema FSM Step (~10.5 ms/tok = 2.1x speedup, 0 B extra VRAM!)
//   Tier 1 (~99%+ of steps): Launch top64_graph_execs_ (all 42 layers + 0-ULP Top-256 export in ~10.5 ms)
//                            and filter those 256 candidates through JsonGrammarFsm in <3 us on CPU.
//   Tier 2 (<1% fallback):   If 0 of the 256 candidates are FSM-legal, compute exact full 120,832 FP32 logits
//                            directly from already-resident scratch_[r].normed_fp16 (ZERO transformer recompute!).
int32_t Hy41Tp4Runner::run_single_token_json_fsm(int32_t token_id, int32_t pos,
                                                 const JsonGrammarFsm& fsm,
                                                 const std::vector<int32_t>& history,
                                                 const SamplingParams& sp,
                                                 std::vector<float>& scratch_logits) {
    prepare_engram_single(token_id, pos);
    h_step_->token_id = token_id;
    h_step_->pos = pos;
    __atomic_thread_fence(__ATOMIC_RELEASE);

    if (!use_uva_kv_ && !top64_graphs_captured_) {
        auto st = capture_decode_top64_graphs();
        if (!st) {
            std::fprintf(stderr, "[HuaTeng W25-FSM] Top-64 graph capture warn: %s\n", st.message.c_str());
        }
    }
    if (top64_graphs_captured_ && !use_uva_kv_) {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(top64_graph_execs_[r], streams_[r]), "fsm_top64_launch", r);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "fsm_top64_sync", r);
        }
    } else {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cuda_ops::launch_embed_lookup_to_ihc4_indirect(
                d_embed_ptr_[r], &d_step_ptr_[r]->token_id, scratch_[r].streams_4xD, cfg_.hidden_size, streams_[r]);
        }
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                record_decode_layer_on_rank(r, l, nullptr, nullptr, false);
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            record_decode_head_on_rank(r, false, false, true);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "fsm_top64_eager_sync", r);
        }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    promote_hot_experts_lru(4);

    // Tier 1: O(256) CPU FSM legality filter on exact FP16 Top-256 candidates (<3 us!)
    std::pair<float, int32_t> legal[256];
    int n_legal = 0;
    float best_v = -1e30f;
    int32_t best_id = cfg_.eos_token_id;
    for (int r = 0; r < num_ranks_; ++r) {
        for (int j = 0; j < 64; ++j) {
            const float v = h_step_->top64_val[r][j];
            const int32_t tid = h_step_->top64_idx[r][j];
            if (tid < 0 || tid >= cfg_.vocab_size) continue;
            const bool is_eos = (tid == cfg_.eos_token_id);
            if (fsm.can_accept_token(vocab_fsm_idx_.token_bytes(tid), is_eos)) {
                legal[n_legal++] = {v, tid};
                if (v > best_v || (v == best_v && tid < best_id)) {
                    best_v = v;
                    best_id = tid;
                }
            }
        }
    }
    if (n_legal > 0) {
        if (sp.greedy || sp.temperature <= 0.01f) {
            return best_id;
        }
        return TokenSampler::sample_top256_coupled_gumbel(legal, n_legal, history, sp, pos);
    }

    // Tier 2 (<1% exact fallback): Full 120,832-vocab FP16 LM Head from already-resident scratch_[r].normed_fp16!
    fsm_fallbacks_telemetry_.fetch_add(1, std::memory_order_relaxed);
    if (static_cast<int32_t>(scratch_logits.size()) < cfg_.vocab_size) {
        scratch_logits.resize(cfg_.vocab_size, -1e9f);
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cuda_ops::launch_sm75_fp16_gemv(
            d_lm_head_fp16_[r], scratch_[r].normed_fp16, scratch_[r].local_logits,
            vocab_cnt_[r], cfg_.hidden_size, 1.0f, false, streams_[r]);
        cudaMemcpyAsync(scratch_logits.data() + static_cast<size_t>(vocab_off_[r]),
                        scratch_[r].local_logits,
                        static_cast<size_t>(vocab_cnt_[r]) * sizeof(float),
                        cudaMemcpyDeviceToHost, streams_[r]);
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "fsm_fallback_head_sync", r);
    }
    return fsm.pick_best_legal_token(scratch_logits, vocab_fsm_idx_);
}

int32_t Hy41Tp4Runner::run_single_token(int32_t token_id, int32_t pos,
                                        bool greedy, bool use_graph, bool profile,
                                        const AdapterManager& adapters,
                                        const AdapterSelection& active_adapters,
                                        std::vector<float>* out_host_logits) {
    prepare_engram_single(token_id, pos);
    h_step_->token_id = token_id;
    h_step_->pos = pos;
    __atomic_thread_fence(__ATOMIC_RELEASE);

    const bool can_graph = use_graph && greedy && !profile && active_adapters.empty();
    if (can_graph && !graphs_captured_) {
        auto st = capture_decode_graphs();
        if (!st) {
            std::fprintf(stderr, "[HuaTeng TP4] Graph capture warning: %s (falling back to eager)\n", st.message.c_str());
        }
    }

    if (can_graph && graphs_captured_) {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaError_t e1 = cudaGraphLaunch(graph_execs_[r], streams_[r]);
            if (e1 != cudaSuccess) {
                std::fprintf(stderr, "[CUDA ERR] graph launch r=%d: %s\n", r, cudaGetErrorString(e1));
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaError_t e2 = cudaStreamSynchronize(streams_[r]);
            if (e2 != cudaSuccess) {
                std::fprintf(stderr, "[CUDA ERR] graph sync r=%d pos=%d: %s\n", r, pos, cudaGetErrorString(e2));
            }
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        promote_hot_experts_lru(4);
        return h_step_->next_token_out;
    }

    // Eager launch (for profiling, LoRA adapters, or T>0 sampling):
    // Direct sequential enqueue when !profile avoids thread-spawn/mutex jitter; threads used when profile syncs rank 0 per layer.
    if (profile) {
        std::vector<std::thread> ths;
        ths.reserve(num_ranks_);
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                record_decode_step_on_rank(r, greedy, &adapters, &active_adapters, true);
                cudaStreamSynchronize(streams_[r]);
            });
        }
        for (auto& th : ths) th.join();
    } else {
        // Layer-interleaved enqueue across all 4 GPUs: max ~24 kernels queued ahead per GPU -> 0 pushbuffer deadlock, 0 thread overhead!
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cuda_ops::launch_embed_lookup_to_ihc4_indirect(
                d_embed_ptr_[r], &d_step_ptr_[r]->token_id, scratch_[r].streams_4xD, cfg_.hidden_size, streams_[r]);
        }
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                record_decode_layer_on_rank(r, l, &adapters, &active_adapters, false);
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            record_decode_head_on_rank(r, greedy, false);
            if (!greedy && out_host_logits) {
                cudaMemcpyAsync(out_host_logits->data() + static_cast<size_t>(vocab_off_[r]),
                                scratch_[r].local_logits,
                                static_cast<size_t>(vocab_cnt_[r]) * sizeof(float),
                                cudaMemcpyDeviceToHost, streams_[r]);
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaError_t es = cudaStreamSynchronize(streams_[r]);
            if (es != cudaSuccess) {
                std::fprintf(stderr, "[CUDA ERR] eager sync r=%d pos=%d: %s\n", r, pos, cudaGetErrorString(es));
                std::fflush(stderr);
            }
        }
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    promote_hot_experts_lru(4);
    return greedy ? h_step_->next_token_out : 0;
}

void Hy41Tp4Runner::promote_hot_experts_lru(int32_t max_swaps, bool immediate_admit) {
    if (!expert_cache_enabled_ || !h_expert_touched_ || max_swaps <= 0) return;
    const int32_t num_moe_layers = cfg_.num_hidden_layers - cfg_.first_k_dense_replace;
    const int32_t E = cfg_.n_routed_experts;
    const size_t total_e = static_cast<size_t>(num_moe_layers) * static_cast<size_t>(E);
    const size_t shard_bytes = expert_bytes_per_shard_;

    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    ++exp_lru_clock_;

    struct SwapItem {
        int32_t moe_idx;
        int32_t e_in;
        int32_t e_out;
        int32_t v_slot;
        int32_t h_slot;
    };
    std::vector<SwapItem> swaps;
    swaps.reserve(static_cast<size_t>(std::min<int32_t>(max_swaps, 256)));

    // Pass 1: Update LRU clocks & telemetry for all touched experts across all 41 layers.
    //   2-Hit Admission Filter (when !immediate_admit): blocks 1-hit wonder thrash so warm experts stay hot!
    const int32_t start_m = exp_swap_cursor_ % num_moe_layers;
    for (int32_t step = 0; step < num_moe_layers; ++step) {
        const int32_t m = (start_m + step) % num_moe_layers;
        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(E);
        const uint8_t* t_row = h_expert_touched_ + base;
        for (int32_t e = 0; e < E; ++e) {
            if (t_row[e] == 0) continue;
            const size_t idx = base + static_cast<size_t>(e);
            exp_lru_[idx] = exp_lru_clock_;
            if (exp_in_vram_[idx]) {
                ++exp_cache_hits_;
            } else {
                ++exp_cache_misses_;
                if (!immediate_admit && exp_cache_swaps_ >= 800) {
                    if (exp_miss_cnt_[idx] < 255) ++exp_miss_cnt_[idx];
                    if (exp_miss_cnt_[idx] < 2) continue; // Steady-state 2-hit admission blocks 1-hit wonder thrash!
                }
                if (static_cast<int32_t>(swaps.size()) < max_swaps) {
                    int32_t victim = -1;
                    uint64_t min_lru = ~uint64_t(0);
                    for (int32_t cand = 0; cand < E; ++cand) {
                        const size_t cidx = base + static_cast<size_t>(cand);
                        if (exp_in_vram_[cidx] && h_expert_touched_[cidx] == 0 && exp_lru_[cidx] < min_lru) {
                            min_lru = exp_lru_[cidx];
                            victim = cand;
                        }
                    }
                    if (victim >= 0) {
                        h_expert_touched_[base + static_cast<size_t>(victim)] = 2;
                        exp_miss_cnt_[idx] = 0;
                        exp_miss_cnt_[base + static_cast<size_t>(victim)] = 0;
                        swaps.push_back({m, e, victim, exp_slot_[base + static_cast<size_t>(victim)], exp_slot_[idx]});
                    }
                }
            }
        }
    }
    if (!swaps.empty()) {
        exp_swap_cursor_ = (swaps.back().moe_idx + 1) % num_moe_layers;
    }

    // Clear touch bitmap BEFORE next GPU step launches!
    std::memset(h_expert_touched_, 0, total_e);
    __atomic_thread_fence(__ATOMIC_RELEASE);

    if (swaps.empty()) return;

    const int32_t n_swaps = static_cast<int32_t>(swaps.size());
    if (expert_shadow_host_) {
        // ZERO-EVICTION IMMUTABLE HOST-SHADOW FAST PATH:
        //   - Eviction = 0 bytes (e_out is ALREADY permanently in h_host_expert_slab_[r][base + e_out]!)
        //   - Promotion = single 58us 1-way async H2D on streams_[r] (ZERO D2H, ZERO CPU memcpy, ZERO sync!)
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            uint8_t* v_slab = static_cast<uint8_t*>(mem_->get_slab_base(r));
            uint8_t* h_slab = static_cast<uint8_t*>(h_host_expert_slab_[r]);
            uint8_t* d_slab = d_host_expert_slab_[r];
            for (int32_t i = 0; i < n_swaps; ++i) {
                const auto& sw = swaps[static_cast<size_t>(i)];
                const size_t base  = static_cast<size_t>(sw.moe_idx) * static_cast<size_t>(E);
                const size_t v_off = (static_cast<size_t>(sw.moe_idx) * static_cast<size_t>(vram_per_layer_) + static_cast<size_t>(sw.v_slot)) * shard_bytes;
                const size_t h_in  = (base + static_cast<size_t>(sw.e_in))  * shard_bytes;
                const size_t h_out = (base + static_cast<size_t>(sw.e_out)) * shard_bytes;
                uint8_t* v_ptr = v_slab + v_off;
                cudaMemcpyAsync(v_ptr, h_slab + h_in, shard_bytes, cudaMemcpyHostToDevice, streams_[r]);
                h_expert_ptrs_[r][base + static_cast<size_t>(sw.e_in)]  = v_ptr;
                h_expert_ptrs_[r][base + static_cast<size_t>(sw.e_out)] = d_slab + h_out;
            }
            cudaMemcpyAsync(d_expert_ptrs_[r], h_expert_ptrs_[r],
                            total_e * sizeof(uint8_t*), cudaMemcpyHostToDevice, streams_[r]);
        }
        for (int32_t i = 0; i < n_swaps; ++i) {
            const auto& sw = swaps[static_cast<size_t>(i)];
            const size_t base = static_cast<size_t>(sw.moe_idx) * static_cast<size_t>(E);
            exp_in_vram_[base + static_cast<size_t>(sw.e_in)]  = 1;
            exp_slot_[base + static_cast<size_t>(sw.e_in)]     = sw.v_slot;
            exp_in_vram_[base + static_cast<size_t>(sw.e_out)] = 0;
            exp_slot_[base + static_cast<size_t>(sw.e_out)]    = sw.e_out;
        }
    } else {
        // Low-RAM fallback: pipelined disjoint VRAM <-> Host bounce swaps
        for (int32_t b0 = 0; b0 < n_swaps; b0 += kSwapBounceSlots) {
            const int32_t cnt = std::min<int32_t>(kSwapBounceSlots, n_swaps - b0);
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                uint8_t* v_slab = static_cast<uint8_t*>(mem_->get_slab_base(r));
                uint8_t* h_slab = static_cast<uint8_t*>(h_host_expert_slab_[r]);
                uint8_t* d_slab = d_host_expert_slab_[r];
                uint8_t* bounce = static_cast<uint8_t*>(h_swap_bounce_[r]);
                for (int32_t i = 0; i < cnt; ++i) {
                    const auto& sw = swaps[static_cast<size_t>(b0 + i)];
                    const size_t v_off = (static_cast<size_t>(sw.moe_idx) * static_cast<size_t>(vram_per_layer_) + static_cast<size_t>(sw.v_slot)) * shard_bytes;
                    const size_t h_off = (static_cast<size_t>(sw.moe_idx) * static_cast<size_t>(host_per_layer_) + static_cast<size_t>(sw.h_slot)) * shard_bytes;
                    uint8_t* v_ptr = v_slab + v_off;
                    uint8_t* h_ptr = h_slab + h_off;
                    uint8_t* d_ptr = d_slab + h_off;
                    uint8_t* b_ptr = bounce + static_cast<size_t>(i) * shard_bytes;
                    cudaMemcpyAsync(b_ptr, v_ptr, shard_bytes, cudaMemcpyDeviceToHost, streams_[r]);
                    cudaMemcpyAsync(v_ptr, h_ptr, shard_bytes, cudaMemcpyHostToDevice, streams_[r]);
                    const size_t base = static_cast<size_t>(sw.moe_idx) * static_cast<size_t>(E);
                    h_expert_ptrs_[r][base + static_cast<size_t>(sw.e_in)]  = v_ptr;
                    h_expert_ptrs_[r][base + static_cast<size_t>(sw.e_out)] = d_ptr;
                }
            }
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "expert_lru_swap_dma", r);
            }
            #pragma omp parallel for schedule(static) num_threads(num_ranks_)
            for (int r = 0; r < num_ranks_; ++r) {
                uint8_t* h_slab = static_cast<uint8_t*>(h_host_expert_slab_[r]);
                uint8_t* bounce = static_cast<uint8_t*>(h_swap_bounce_[r]);
                for (int32_t i = 0; i < cnt; ++i) {
                    const auto& sw = swaps[static_cast<size_t>(b0 + i)];
                    const size_t h_off = (static_cast<size_t>(sw.moe_idx) * static_cast<size_t>(host_per_layer_) + static_cast<size_t>(sw.h_slot)) * shard_bytes;
                    std::memcpy(h_slab + h_off, bounce + static_cast<size_t>(i) * shard_bytes, shard_bytes);
                }
            }
            for (int32_t i = 0; i < cnt; ++i) {
                const auto& sw = swaps[static_cast<size_t>(b0 + i)];
                const size_t base = static_cast<size_t>(sw.moe_idx) * static_cast<size_t>(E);
                exp_in_vram_[base + static_cast<size_t>(sw.e_in)]  = 1;
                exp_slot_[base + static_cast<size_t>(sw.e_in)]     = sw.v_slot;
                exp_in_vram_[base + static_cast<size_t>(sw.e_out)] = 0;
                exp_slot_[base + static_cast<size_t>(sw.e_out)]    = sw.h_slot;
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaMemcpyAsync(d_expert_ptrs_[r], h_expert_ptrs_[r],
                            total_e * sizeof(uint8_t*), cudaMemcpyHostToDevice, streams_[r]);
        }
    }
    exp_cache_swaps_ += static_cast<uint64_t>(n_swaps);

    static const bool log_lru = (std::getenv("HUATENG_EXPERT_CACHE_LOG") != nullptr &&
                                 std::atoi(std::getenv("HUATENG_EXPERT_CACHE_LOG")) != 0);
    if (log_lru && (exp_lru_clock_ % 25 == 0)) {
        const uint64_t tot = exp_cache_hits_ + exp_cache_misses_;
        std::printf("[HuaTeng Expert-LRU] tick=%llu hits=%llu/%llu (%.2f%%) total_swaps=%llu (last=%d)\n",
                    static_cast<unsigned long long>(exp_lru_clock_),
                    static_cast<unsigned long long>(exp_cache_hits_),
                    static_cast<unsigned long long>(tot),
                    tot ? (100.0 * static_cast<double>(exp_cache_hits_) / static_cast<double>(tot)) : 0.0,
                    static_cast<unsigned long long>(exp_cache_swaps_), n_swaps);
        std::fflush(stdout);
    }
}


} // namespace huateng
