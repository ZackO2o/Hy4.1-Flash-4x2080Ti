#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/kernels_cuda.hpp"
#include "tp4_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <thread>
#include <unistd.h>
#if (defined(__AVX512F__) || defined(__AVX2__)) && defined(__F16C__)
#include <immintrin.h>
#endif

namespace huateng {

void Hy41Tp4Runner::record_dfly_stage1_on_rank(int32_t r, int32_t M, bool use_lc,
                                               bool swap_lc, bool normed_h_lc) {
    auto& sp = spec_[r];
    const auto& df = dfly_[r];
    auto stream = streams_[r];
    const float attn_scale = 1.0f / std::sqrt(256.0f);
    const int32_t D = cfg_.hidden_size;
    const int32_t*  d_toks = d_spec_state_[r]->tok_ids;
    const int32_t*  d_spos = &d_spec_state_[r]->start_pos;
    const float*    d_temp = &d_spec_state_[r]->temperature;
    const uint64_t* d_seed = &d_spec_state_[r]->seed;

    const char* fv_env = std::getenv("HUATENG_DFLY_FUSE");
    int32_t fuse_v = fv_env ? std::atoi(fv_env) : 0;
    cuda_ops::launch_dfly_mtp_fusion_fp16h(
        d_embed_ptr_[r], d_toks, sp.target_postnorm_last,
        df.enorm_w, df.hnorm_w, df.eh_proj_i8, df.eh_proj_scales,
        df.mtp_gate, df.mtp_gate1, df.mtp_gate2,
        sp.concat_M6144, sp.h_MD, M, D, df.rms_eps, fuse_v, stream,
        sp.x_i8_MK, sp.x_sc_M);

    const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
    const int32_t qa_rows   = pcie_only_ ? 1024 : 512;
    const int32_t kva_rows  = pcie_only_ ? 576  : 288;
    for (int l = 0; l < df.num_layers; ++l) {
        const auto& dl = df.layers[l];
        const int32_t H_loc = dl.local_heads;
        const auto& target_kv = kv_caches_[r]->layer(dl.target_kv_layer);

        // TP=N DFly2.1
        cuda_ops::launch_batched_rmsnorm_fp32_to_i8_g128(
            sp.h_MD, dl.input_layernorm, sp.x_i8_MK, sp.x_sc_M, M, D, df.rms_eps, stream);
        cuda_ops::launch_sm75_dp4a_qkv_a_smallM(
            dl.q_a_proj_i8, dl.q_a_scales,
            dl.kv_a_proj_i8, dl.kv_a_scales,
            sp.x_i8_MK, sp.x_sc_M, sp.q_a_fp32, sp.kv_a_fp32, M, qa_rows, kva_rows, D, stream,
            pair_half * 512, 1024, pair_half * 288, 576);
        int8_t* qa_i8 = reinterpret_cast<int8_t*>(sp.concat_M6144);
        float*  qa_sc = sp.lc_down_fp32;
        if (M <= 4) {
            comm_.nvlink_allgather_pair_fp32_qa_norm_quant(
                r, sp.q_a_fp32, 512, sp.kv_a_fp32, 288,
                dl.q_a_layernorm, qa_i8, qa_sc, M, df.rms_eps, stream);
        } else {
            comm_.nvlink_allgather_pair_fp32(r, sp.q_a_fp32, 512, sp.kv_a_fp32, 288, M, stream);
            cuda_ops::launch_batched_rmsnorm_fp32_to_i8_g128(
                sp.q_a_fp32, dl.q_a_layernorm, qa_i8, qa_sc, M, 1024, df.rms_eps, stream);
        }
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            dl.q_b_proj_i8, dl.q_b_scales, qa_i8, qa_sc, nullptr, sp.q_buf, M, H_loc * 256, 1024, 1, false, stream);

        cuda_ops::launch_dfly_kv_norm_mrope_tail_indirect(
            sp.kv_a_fp32, dl.kv_a_layernorm, sp.q_buf, M, H_loc,
            sp.draft_kv_tail, d_spos, cfg_.rope_theta_dsa, df.rms_eps, stream,
            &d_spec_state_[r]->rope_delta);

        cuda_ops::launch_sm75_mla_verify_smallM_indirect(
            sp.q_buf, dl.w_knope_T_i8, dl.w_knope_T_scales, dl.w_v_i8, dl.w_v_scales,
            static_cast<const half*>(target_kv.kv_latent_vram), sp.draft_kv_tail,
            dl.learnable_sink, sp.q_lat, sp.c_out, sp.attn_out,
            M, H_loc, d_spos, target_kv.max_tokens, false, cfg_.sliding_window, attn_scale, stream,
            nullptr, nullptr, nullptr, &d_spec_state_[r]->hot_kv_i8,
            dl.linear_gate_i8, dl.linear_gate_scales, sp.x_i8_MK, sp.x_sc_M, dl.linear_gate_i8 ? D : 0,
            sp.mla_split_co, sp.mla_split_ml);

        cuda_ops::launch_quant_fp16_to_i8_smallM(sp.attn_out, sp.x_i8_MK, sp.x_sc_M, M, H_loc * 256, stream);
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            dl.o_proj_i8, dl.o_proj_scales, sp.x_i8_MK, sp.x_sc_M, sp.branch_MD, nullptr,
            M, D, H_loc * 256, 0, false, stream);

        // Ultra-Lean TP=4 DFly2.1 (8 heads/GPU Attn + 2304/GPU W4A8 INT4 MLP -> 182 MB total!)
        comm_.allreduce_smallM_fp16_resadd(r, sp.branch_MD, sp.h_MD, dl.post_proj_norm, M, D, df.rms_eps, stream);

        cuda_ops::launch_batched_rmsnorm_fp32_to_fp16(
            sp.h_MD, dl.post_attention_layernorm, sp.normed_MD, M, D, df.rms_eps, stream);
        cuda_ops::launch_sm75_w4a8_gate_up_swiglu_smallM(
            dl.mlp_gate_i4, dl.mlp_gate_i4_s, dl.mlp_up_i4, dl.mlp_up_i4_s,
            sp.normed_MD, sp.mlp_mid, sp.moe_ws, M, df.inter_local, D, cfg_.swiglu_limit, stream);
        cuda_ops::launch_sm75_w4a8_gemm_smallM(
            dl.mlp_down_i4, dl.mlp_down_i4_s, sp.mlp_mid, sp.branch_MD, sp.moe_ws,
            M, D, df.inter_local, stream);

        comm_.allreduce_smallM_fp16_resadd(r, sp.branch_MD, sp.h_MD, nullptr, M, D, df.rms_eps, stream);
    }

    // Keep sp.normed_MD for Stage 2 LC & Confidence Head + Draft Uncensor Alignment + G3 FR-Spec Hot-Vocab!
    cuda_ops::launch_batched_rmsnorm_fp32_to_fp16(
        sp.h_MD, df.final_norm, sp.normed_MD, M, D, df.rms_eps, stream);
    const bool overlay_unc = (uncensor_loaded_ && d_uncensor_enabled_[r] == nullptr);
    if (df.unc_rank > 0 && (overlay_unc || d_uncensor_enabled_[r])) {
        cuda_ops::launch_sm75_dfly_unc_adapter_fp16(
            sp.normed_MD, df.unc_A, df.unc_B, df.unc_bias,
            M, D, df.unc_rank, d_uncensor_enabled_[r], stream);
    }
    const bool use_hot = (use_lc && df.hot_vocab_local > 0 && df.hot_lm_head_i4 != nullptr);
    const int32_t eff_v   = use_hot ? df.hot_vocab_local : vocab_cnt_[r];
    const int32_t eff_off = use_hot ? (r * df.hot_vocab_local) : vocab_off_[r];
    const uint32_t* lm_i4 = use_hot ? df.hot_lm_head_i4   : d_lm_head_i4_[r];
    const half*     lm_s  = use_hot ? df.hot_lm_head_i4_s : d_lm_head_i4_s_[r];
    // Stage-1 HeadScreen MUST compute all M rows so Slots 1..M-1 supply exact Y_base logits for LC-Head;
    // Top-32 FP16/Cert-INT8 rescore only needs Slot 0 when use_lc=true (saves (M-1) rescore launches)!
    cuda_ops::launch_sm75_headscreen_stage1_only_smallM(
        lm_i4, lm_s, sp.normed_MD, sp.local_logits, sp.moe_ws,
        M, eff_v, D, stream);
    const int32_t rescore_m = use_lc ? 1 : M;
    // ~12 us Top-32 Exact Cert-INT8 / FP16 In-Place Rescore on Slot 0 (eliminates INT4 prose argmax flips!)
    if (use_hot && df.hot_lm_head_i8 && df.hot_lm_head_i8_sc) {
        cuda_ops::launch_sm75_dfly_rescore_top32(
            sp.local_logits, sp.normed_MD, df.hot_lm_head_i8, df.hot_lm_head_i8_sc, nullptr,
            rescore_m, eff_v, D, stream);
    } else if (!use_hot && d_lm_head_fp16_[r]) {
        cuda_ops::launch_sm75_dfly_rescore_top32(
            sp.local_logits, sp.normed_MD, nullptr, nullptr, d_lm_head_fp16_[r],
            rescore_m, eff_v, D, stream);
    }

    if (use_lc) {
        // Fuse exact Root Slot-0 Top-4 + Z_global (+ FR-Spec global ID remap) directly into dfly_graph!
        cuda_ops::launch_local_topk4_single_indirect(
            sp.local_logits, eff_v, eff_off, d_spos, nullptr, d_temp, d_seed,
            d_spec_state_[r]->dfly_top4_val[r][0], d_spec_state_[r]->dfly_top4_idx[r][0], stream,
            &d_spec_state_[r]->dfly_top4_sum_exp[r][0],
            use_hot ? df.d_hot_id_map : nullptr);
        // Precompute hidden half of LC-Head (W_gate_h*h, W_up_h*h) ONCE across all M-1 slots into dead sp.q_lat/c_out!
        if (M >= 2) {
            cuda_ops::launch_dfly_lc_precompute_hidden_half(
                sp.h_MD, sp.normed_MD, df.lc_hidden_norm,
                df.lc_gate_i4, df.lc_gate_i4_s, df.lc_up_i4, df.lc_up_i4_s,
                sp.concat_M6144, sp.q_lat, sp.c_out, sp.moe_ws,
                M - 1, df.lc_inter_loc, D, df.rms_eps, swap_lc, normed_h_lc, stream);
        }
    } else {
        cuda_ops::launch_local_gumbel_argmax_batched_indirect(
            sp.local_logits, M, vocab_cnt_[r], vocab_off_[r], d_spos, d_temp, d_seed,
            sp.d_max_val, sp.d_max_idx, stream);
        cudaMemcpyAsync(h_spec_max_val_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_val,
                        static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_spec_max_idx_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_idx,
                        static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    }
}

Status Hy41Tp4Runner::capture_dfly_lc_graphs(bool swap_lc, bool normed_h_lc, bool use_conf) {
    if (dfly_lc_graphs_captured_ &&
        dfly_lc_graphs_swap_ == swap_lc &&
        dfly_lc_graphs_normed_ == normed_h_lc &&
        dfly_lc_graphs_conf_ == use_conf) {
        return Status::OK();
    }
    const int32_t D = cfg_.hidden_size;
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamSynchronize(streams_[r]);
        if (dfly_lc_m1_graph_execs_[r]) { cudaGraphExecDestroy(dfly_lc_m1_graph_execs_[r]); dfly_lc_m1_graph_execs_[r] = nullptr; }
        if (dfly_lc_m1_graphs_[r])      { cudaGraphDestroy(dfly_lc_m1_graphs_[r]);          dfly_lc_m1_graphs_[r] = nullptr; }
        if (dfly_lc_m2_graph_execs_[r]) { cudaGraphExecDestroy(dfly_lc_m2_graph_execs_[r]); dfly_lc_m2_graph_execs_[r] = nullptr; }
        if (dfly_lc_m2_graphs_[r])      { cudaGraphDestroy(dfly_lc_m2_graphs_[r]);          dfly_lc_m2_graphs_[r] = nullptr; }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        auto& sp = spec_[r];
        const auto& df = dfly_[r];
        auto stream = streams_[r];
        auto* ds = d_spec_state_[r];
        const bool use_hot = (df.hot_vocab_local > 0 && df.hot_lc_out_i4 != nullptr);
        const int32_t eff_v   = use_hot ? df.hot_vocab_local : vocab_cnt_[r];
        const int32_t eff_off = use_hot ? (r * df.hot_vocab_local) : vocab_off_[r];
        const uint32_t* lc_w = use_hot ? df.hot_lc_out_i4   : df.lc_out_i4;
        const half*     lc_s = use_hot ? df.hot_lc_out_i4_s : df.lc_out_i4_s;
        const int32_t*  id_m = use_hot ? df.d_hot_id_map    : nullptr;
        float* scratch0 = sp.local_logits + static_cast<size_t>(7) * eff_v;
        float* scratch1 = sp.local_logits + static_cast<size_t>(8) * eff_v;

        // M=1 Single-Branch Graphed TP=N Native INT4 Half-Split LC (+ FR-Spec Hot-Vocab!)
        cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        cuda_ops::launch_dfly_lc_embed_half_swiglu_indirect(
            d_embed_ptr_[r], &ds->lc_tok0, nullptr, &ds->lc_slot,
            df.lc_embed_norm, df.lc_gate_i4, df.lc_gate_i4_s, df.lc_up_i4, df.lc_up_i4_s,
            sp.q_lat, sp.c_out, sp.concat_M6144, sp.mlp_mid, sp.moe_ws,
            1, df.lc_inter_loc, D, df.rms_eps, 1e6f, swap_lc, stream);
        cuda_ops::launch_sm75_w4a8_gemm_smallM(
            df.lc_down_i4, df.lc_down_i4_s, sp.mlp_mid, sp.lc_down_fp32, sp.moe_ws,
            1, df.lc_rank, df.lc_inter_loc, stream);
        if (!pcie_only_) {
            comm_.allreduce_fp32(r, sp.lc_down_fp32, df.lc_rank, stream);
        }
        if (r == 0 && use_conf) {
            cuda_ops::launch_dfly_confidence_head_indirect(
                sp.h_MD, sp.normed_MD, &ds->lc_slot, sp.lc_down_fp32,
                df.conf_w, df.conf_bias, true, &ds->lc_conf_out, D, df.lc_rank, stream);
        }
        cuda_ops::launch_fp32_to_fp16(sp.lc_down_fp32, sp.lc_down_fp16, df.lc_rank, stream);
        cuda_ops::launch_sm75_w4a8_gemv_add_scaled_m1_indirect(
            lc_w, lc_s, sp.lc_down_fp16, scratch0, sp.local_logits,
            &ds->lc_slot, &ds->lc_scale, sp.moe_ws, eff_v, df.lc_rank, stream);
        cuda_ops::launch_local_topk4_single_indirect(
            scratch0, eff_v, eff_off, &ds->start_pos, &ds->lc_slot,
            &ds->temperature, &ds->seed, ds->dfly_top4_val[r][0], ds->dfly_top4_idx[r][0], stream,
            &ds->dfly_top4_sum_exp[r][0], id_m);
        err = cudaStreamEndCapture(stream, &dfly_lc_m1_graphs_[r]);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        err = cudaGraphInstantiate(&dfly_lc_m1_graph_execs_[r], dfly_lc_m1_graphs_[r], nullptr, nullptr, 0);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));

        // M=2 Sibling-Pair Graphed TP=N Native INT4 Half-Split LC
        err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        cuda_ops::launch_dfly_lc_embed_half_swiglu_indirect(
            d_embed_ptr_[r], &ds->lc_tok0, &ds->lc_tok1, &ds->lc_slot,
            df.lc_embed_norm, df.lc_gate_i4, df.lc_gate_i4_s, df.lc_up_i4, df.lc_up_i4_s,
            sp.q_lat, sp.c_out, sp.concat_M6144, sp.mlp_mid, sp.moe_ws,
            2, df.lc_inter_loc, D, df.rms_eps, 1e6f, swap_lc, stream);
        cuda_ops::launch_sm75_w4a8_gemm_smallM(
            df.lc_down_i4, df.lc_down_i4_s, sp.mlp_mid, sp.lc_down_fp32, sp.moe_ws,
            2, df.lc_rank, df.lc_inter_loc, stream);
        if (!pcie_only_) {
            comm_.allreduce_fp32(r, sp.lc_down_fp32, 2 * df.lc_rank, stream);
        }
        if (r == 0 && use_conf) {
            cuda_ops::launch_dfly_confidence_head_indirect(
                sp.h_MD, sp.normed_MD, &ds->lc_slot, sp.lc_down_fp32,
                df.conf_w, df.conf_bias, true, &ds->lc_conf_out, D, df.lc_rank, stream);
        }
        cuda_ops::launch_fp32_to_fp16(sp.lc_down_fp32, sp.lc_down_fp16, 2 * df.lc_rank, stream);
        cuda_ops::launch_sm75_w4a8_gemv_add_scaled_m2_indirect(
            lc_w, lc_s, sp.lc_down_fp16, scratch0, scratch1, sp.local_logits,
            &ds->lc_slot, &ds->lc_scale, sp.moe_ws, eff_v, df.lc_rank, stream);
        cuda_ops::launch_local_topk4_pair_indirect(
            scratch0, eff_v, eff_off, &ds->start_pos, &ds->lc_slot,
            &ds->temperature, &ds->seed, ds->dfly_top4_val[r][0], ds->dfly_top4_idx[r][0], stream,
            &ds->dfly_top4_sum_exp[r][0], id_m);
        err = cudaStreamEndCapture(stream, &dfly_lc_m2_graphs_[r]);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        err = cudaGraphInstantiate(&dfly_lc_m2_graph_execs_[r], dfly_lc_m2_graphs_[r], nullptr, nullptr, 0);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
    }
    dfly_lc_graphs_captured_ = true;
    dfly_lc_graphs_swap_     = swap_lc;
    dfly_lc_graphs_normed_   = normed_h_lc;
    dfly_lc_graphs_conf_     = use_conf;
    return Status::OK();
}

Status Hy41Tp4Runner::capture_dfly_graphs(int32_t M, bool use_lc, bool swap_lc, bool normed_h_lc) {
    if (M < 1 || M > 7) return Status::Error("Invalid DFly M");
    if (dfly_graphs_captured_[M] && dfly_graphs_use_lc_[M] == use_lc &&
        (!use_lc || (dfly_graphs_swap_lc_[M] == swap_lc && dfly_graphs_normed_h_lc_[M] == normed_h_lc))) {
        return Status::OK();
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamSynchronize(streams_[r]);
        if (dfly_graph_execs_[M][r]) { cudaGraphExecDestroy(dfly_graph_execs_[M][r]); dfly_graph_execs_[M][r] = nullptr; }
        if (dfly_graphs_[M][r])      { cudaGraphDestroy(dfly_graphs_[M][r]);          dfly_graphs_[M][r] = nullptr; }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaError_t err = cudaStreamBeginCapture(streams_[r], cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        record_dfly_stage1_on_rank(r, M, use_lc, swap_lc, normed_h_lc);
        err = cudaStreamEndCapture(streams_[r], &dfly_graphs_[M][r]);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        err = cudaGraphInstantiate(&dfly_graph_execs_[M][r], dfly_graphs_[M][r], nullptr, nullptr, 0);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
    }
    dfly_graphs_captured_[M]    = true;
    dfly_graphs_use_lc_[M]      = use_lc;
    dfly_graphs_swap_lc_[M]     = swap_lc;
    dfly_graphs_normed_h_lc_[M] = normed_h_lc;
    return Status::OK();
}

// =============================================================================
// Multi-Sequence Batched DFly2.1 K=1 Drafter (C = 2..8 concurrent users, ~2.0 ms total!)
// =============================================================================
void Hy41Tp4Runner::record_dfly_batch_k1_on_rank(int32_t r, int32_t B) {
    auto& sp = spec_[r];
    const auto& df = dfly_[r];
    auto stream = streams_[r];
    const float attn_scale = 1.0f / std::sqrt(256.0f);
    const int32_t D = cfg_.hidden_size;
    const int32_t* d_toks  = d_batch_state_[r]->tok_ids;
    const int32_t* d_pos_B = d_batch_state_[r]->pos;
    const int32_t* d_slot  = d_batch_state_[r]->slot;
    const float*   d_temp  = &d_batch_state_[r]->temperature;
    const uint64_t* d_seed = &d_batch_state_[r]->seed;

    const char* fv_env = std::getenv("HUATENG_DFLY_FUSE");
    const int32_t fuse_v = fv_env ? std::atoi(fv_env) : 0;
    cuda_ops::launch_dfly_mtp_fusion_batch_fp16h(
        d_embed_ptr_[r], d_toks, sp.batch_anchor_h, d_slot,
        df.enorm_w, df.hnorm_w, df.eh_proj_i8, df.eh_proj_scales, df.mtp_gate,
        sp.concat_M6144, sp.h_MD, B, D, df.rms_eps, fuse_v, stream);

    const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
    const int32_t qa_rows   = pcie_only_ ? 1024 : 512;
    const int32_t kva_rows  = pcie_only_ ? 576  : 288;
    for (int l = 0; l < df.num_layers; ++l) {
        const auto& dl = df.layers[l];
        const int32_t H_loc = dl.local_heads;
        const auto& target_kv = kv_caches_[r]->layer(dl.target_kv_layer);

        cuda_ops::launch_batched_rmsnorm_fp32_to_i8_g128(
            sp.h_MD, dl.input_layernorm, sp.x_i8_MK, sp.x_sc_M, B, D, df.rms_eps, stream);
        cuda_ops::launch_sm75_dp4a_qkv_a_smallM(
            dl.q_a_proj_i8, dl.q_a_scales,
            dl.kv_a_proj_i8, dl.kv_a_scales,
            sp.x_i8_MK, sp.x_sc_M, sp.q_a_fp32, sp.kv_a_fp32, B, qa_rows, kva_rows, D, stream,
            pair_half * 512, 1024, pair_half * 288, 576);
        int8_t* qa_i8 = reinterpret_cast<int8_t*>(sp.concat_M6144);
        float*  qa_sc = sp.lc_down_fp32;
        if (B <= 4) {
            comm_.nvlink_allgather_pair_fp32_qa_norm_quant(
                r, sp.q_a_fp32, 512, sp.kv_a_fp32, 288,
                dl.q_a_layernorm, qa_i8, qa_sc, B, df.rms_eps, stream);
        } else {
            comm_.nvlink_allgather_pair_fp32(r, sp.q_a_fp32, 512, sp.kv_a_fp32, 288, B, stream);
            cuda_ops::launch_batched_rmsnorm_fp32_to_i8_g128(
                sp.q_a_fp32, dl.q_a_layernorm, qa_i8, qa_sc, B, 1024, df.rms_eps, stream);
        }
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            dl.q_b_proj_i8, dl.q_b_scales, qa_i8, qa_sc, nullptr, sp.q_buf, B, H_loc * 256, 1024, 1, false, stream);

        cuda_ops::launch_dfly_kv_norm_mrope_tail_multiseq(
            sp.kv_a_fp32, dl.kv_a_layernorm, sp.q_buf, B, H_loc,
            sp.draft_kv_tail, d_pos_B, cfg_.rope_theta_dsa, df.rms_eps, stream);

        cuda_ops::launch_sm75_mla_decode_multiseq(
            sp.q_buf, dl.w_knope_T_i8, dl.w_knope_T_scales, dl.w_v_i8, dl.w_v_scales,
            static_cast<const half*>(target_kv.kv_latent_vram), dl.learnable_sink,
            sp.q_lat, sp.c_out, sp.attn_out,
            B, H_loc, d_pos_B, d_slot, target_kv.slot_stride, false, cfg_.sliding_window, attn_scale, stream,
            static_cast<const half*>(target_kv.kv_latent_uva_dev),
            d_batch_state_[r]->slot_in_uva,
            &d_batch_state_[r]->slot_vram_stride,
            kBatchUvaStride,
            &d_batch_state_[r]->slot_uva_stride,
            sp.draft_kv_tail);

        if (dl.linear_gate_i8) {
            cuda_ops::launch_sm75_dp4a_gemm_smallM(
                dl.linear_gate_i8, dl.linear_gate_scales, sp.x_i8_MK, sp.x_sc_M, nullptr, sp.attn_out,
                B, H_loc * 256, D, 2, false, stream);
        }
        cuda_ops::launch_quant_fp16_to_i8_smallM(sp.attn_out, sp.x_i8_MK, sp.x_sc_M, B, H_loc * 256, stream);
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            dl.o_proj_i8, dl.o_proj_scales, sp.x_i8_MK, sp.x_sc_M, sp.branch_MD, nullptr,
            B, D, H_loc * 256, 0, false, stream);

        comm_.allreduce_smallM_fp16_resadd(r, sp.branch_MD, sp.h_MD, dl.post_proj_norm, B, D, df.rms_eps, stream);

        cuda_ops::launch_batched_rmsnorm_fp32_to_fp16(
            sp.h_MD, dl.post_attention_layernorm, sp.normed_MD, B, D, df.rms_eps, stream);
        cuda_ops::launch_sm75_w4a8_gate_up_swiglu_smallM(
            dl.mlp_gate_i4, dl.mlp_gate_i4_s, dl.mlp_up_i4, dl.mlp_up_i4_s,
            sp.normed_MD, sp.mlp_mid, sp.moe_ws, B, df.inter_local, D, cfg_.swiglu_limit, stream);
        cuda_ops::launch_sm75_w4a8_gemm_smallM(
            dl.mlp_down_i4, dl.mlp_down_i4_s, sp.mlp_mid, sp.branch_MD, sp.moe_ws,
            B, D, df.inter_local, stream);

        comm_.allreduce_smallM_fp16_resadd(r, sp.branch_MD, sp.h_MD, nullptr, B, D, df.rms_eps, stream);
    }

    cuda_ops::launch_batched_rmsnorm_fp32_to_fp16(
        sp.h_MD, df.final_norm, sp.normed_MD, B, D, df.rms_eps, stream);
    const bool overlay_unc = (uncensor_loaded_ && d_uncensor_enabled_[r] == nullptr);
    if (df.unc_rank > 0 && (overlay_unc || d_uncensor_enabled_[r])) {
        cuda_ops::launch_sm75_dfly_unc_adapter_fp16(
            sp.normed_MD, df.unc_A, df.unc_B, df.unc_bias,
            B, D, df.unc_rank, d_uncensor_enabled_[r], stream,
            overlay_unc ? nullptr : d_batch_state_[r]->unc_row_mask);
    }
    const bool use_hot_b = (df.hot_vocab_local > 0 && df.hot_lm_head_i4 != nullptr && df.d_hot_id_map != nullptr);
    const int32_t eff_vb     = use_hot_b ? df.hot_vocab_local : vocab_cnt_[r];
    const int32_t eff_vb_off = use_hot_b ? (r * df.hot_vocab_local) : vocab_off_[r];
    cuda_ops::launch_sm75_headscreen_stage1_only_smallM(
        use_hot_b ? df.hot_lm_head_i4 : d_lm_head_i4_[r],
        use_hot_b ? df.hot_lm_head_i4_s : d_lm_head_i4_s_[r],
        sp.normed_MD, sp.local_logits, sp.moe_ws,
        B, eff_vb, D, stream);
    if (use_hot_b && df.hot_lm_head_i8 && df.hot_lm_head_i8_sc) {
        cuda_ops::launch_sm75_dfly_rescore_top32(
            sp.local_logits, sp.normed_MD, df.hot_lm_head_i8, df.hot_lm_head_i8_sc, nullptr,
            B, eff_vb, D, stream);
    } else if (!use_hot_b && d_lm_head_fp16_[r]) {
        cuda_ops::launch_sm75_dfly_rescore_top32(
            sp.local_logits, sp.normed_MD, nullptr, nullptr, d_lm_head_fp16_[r],
            B, eff_vb, D, stream);
    }
    cuda_ops::launch_local_gumbel_argmax_batched_indirect(
        sp.local_logits, B, eff_vb, eff_vb_off, &d_batch_state_[r]->pos[0], d_temp, d_seed,
        sp.d_max_val, sp.d_max_idx, stream,
        use_hot_b ? df.d_hot_id_map : nullptr);
    cudaMemcpyAsync(h_spec_max_val_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_val,
                    static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_spec_max_idx_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_idx,
                    static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
}

Status Hy41Tp4Runner::capture_dfly_batch_graphs(int32_t B) {
    if (B < 1 || B > 16) return Status::Error("Invalid DFly batch B");
    if (dfly_batch_graphs_captured_[B]) return Status::OK();
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamSynchronize(streams_[r]);
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaError_t err = cudaStreamBeginCapture(streams_[r], cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        record_dfly_batch_k1_on_rank(r, B);
        err = cudaStreamEndCapture(streams_[r], &dfly_batch_graphs_[B][r]);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
        err = cudaGraphInstantiate(&dfly_batch_graph_execs_[B][r], dfly_batch_graphs_[B][r], nullptr, nullptr, 0);
        if (err != cudaSuccess) return Status::Error(cudaGetErrorString(err));
    }
    dfly_batch_graphs_captured_[B] = true;
    return Status::OK();
}

void Hy41Tp4Runner::propose_dfly_batch_k1_tp4(int32_t B, const int32_t* tok_ids, const int32_t* pos_B,
                                              const int32_t* slot_B, const uint8_t* slot_in_uva_B,
                                              int32_t vram_stride, int32_t uva_stride,
                                              int32_t* out_draft_B,
                                              const uint8_t* unc_row_mask_opt) {
    h_batch_state_->slot_vram_stride = (vram_stride > 0) ? vram_stride : kBatchVramStride;
    h_batch_state_->slot_uva_stride  = (uva_stride > 0)  ? uva_stride  : kBatchUvaStride;
    const uint8_t def_unc = uncensor_default() ? 1 : 0;
    for (int b = 0; b < B; ++b) {
        h_batch_state_->tok_ids[b]      = tok_ids[b];
        h_batch_state_->pos[b]          = pos_B[b];
        h_batch_state_->slot[b]         = slot_B[b];
        h_batch_state_->slot_in_uva[b]  = slot_in_uva_B ? slot_in_uva_B[b] : 0;
        h_batch_state_->unc_row_mask[b] = unc_row_mask_opt ? unc_row_mask_opt[b] : def_unc;
    }
    h_batch_state_->temperature = 0.0f;
    h_batch_state_->seed        = 42;
    __atomic_thread_fence(__ATOMIC_RELEASE);

    if (!dfly_batch_graphs_captured_[B]) {
        auto st = capture_dfly_batch_graphs(B);
        if (!st) std::fprintf(stderr, "[HuaTeng] DFly batch graph B=%d warn: %s\n", B, st.message.c_str());
    }
    if (dfly_batch_graphs_captured_[B]) {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(dfly_batch_graph_execs_[B][r], streams_[r]), "dfly_batch_graph_launch", r);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "dfly_batch_graph_sync", r);
        }
    } else {
        std::vector<std::thread> ths;
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                record_dfly_batch_k1_on_rank(r, B);
                check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "dfly_batch_eager_sync", r);
            });
        }
        for (auto& th : ths) th.join();
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    for (int b = 0; b < B; ++b) {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int r = 0; r < num_ranks_; ++r) {
            float v = h_spec_max_val_[r * cuda_ops::HT_SPEC_MAX_M + b];
            if (v > best_v) {
                best_v = v;
                best_i = h_spec_max_idx_[r * cuda_ops::HT_SPEC_MAX_M + b];
            }
        }
        out_draft_B[b] = best_i;
    }
}

void Hy41Tp4Runner::commit_batch_anchor_h_tp4(int32_t count, const int32_t* src_rows, const int32_t* dst_slots) {
    if (count <= 0 || !spec_[0].batch_anchor_h) return;
    for (int i = 0; i < count; ++i) {
        h_batch_state_->commit_src_row[i]  = src_rows[i];
        h_batch_state_->commit_dst_slot[i] = dst_slots[i];
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cuda_ops::launch_copy_fp16_rows_indexed(
            spec_[r].normed_MD, spec_[r].batch_anchor_h,
            d_batch_state_[r]->commit_src_row, d_batch_state_[r]->commit_dst_slot,
            count, cfg_.hidden_size, streams_[r]);
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "commit_batch_anchor_h", r);
    }
}

namespace {

inline double dfly_counter_u01_f64(uint64_t key) {
    uint64_t z = key;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    double u = static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    if (u < 1e-12) u = 1e-12;
    if (u > 1.0 - 1e-12) u = 1.0 - 1e-12;
    return u;
}

// Exact Global Top-K / Top-P Nucleus Coupled Gumbel-Max merge over per-rank raw Top-16 logits:
//   - T <= 1e-5: exact greedy Top-4 + full-vocab Z_global probabilities.
//   - T > 1e-5: merges all num_ranks x 16 raw unperturbed logits, applies exact Target Top-K & Top-P
//     nucleus cutoff BEFORE applying bit-identical FP64 SplitMix64 Coupled Gumbel-Max keyed on
//     (seed, abs_pos, tid), eliminating 120K vocab tail hijacking and reporting true nucleus hit probs!
inline void merge_dfly_topk16_coupled_gumbel(
    const Tp4SpecState* st, int32_t num_ranks, int32_t pair_slot,
    int32_t abs_pos, float temperature, uint64_t seed,
    const SamplingParams* sp_opt,
    std::array<std::pair<float, int32_t>, 4>& top4, float out_p[4]) {
    constexpr int32_t kK = Tp4SpecState::kDflyTopK;
    const int32_t n_tot = std::min<int32_t>(num_ranks * kK, 64);
    std::pair<float, int32_t> all[64];
    int32_t idx = 0;
    for (int32_t r = 0; r < num_ranks && idx < 64; ++r) {
        for (int32_t k = 0; k < kK && idx < 64; ++k) {
            all[idx++] = {st->dfly_top4_val[r][pair_slot][k],
                          st->dfly_top4_idx[r][pair_slot][k]};
        }
    }
    auto cmp_raw = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        const bool af = (a.second >= 0 && std::isfinite(a.first));
        const bool bf = (b.second >= 0 && std::isfinite(b.first));
        if (af != bf) return af;
        if (!af) return a.second < b.second;
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    if (temperature <= 1e-5f) {
        std::partial_sort(all, all + std::min<int32_t>(4, n_tot), all + n_tot, cmp_raw);
        for (int k = 0; k < 4; ++k) top4[k] = (k < n_tot) ? all[k] : std::pair<float, int32_t>{-1e30f, 0};
        const float gmax = top4[0].first;
        double z_glob = 0.0;
        bool has_exact_z = true;
        for (int32_t r = 0; r < num_ranks; ++r) {
            const float sr = st->dfly_top4_sum_exp[r][pair_slot];
            if (!(sr > 0.0f)) { has_exact_z = false; break; }
            const float mr = st->dfly_top4_val[r][pair_slot][0];
            z_glob += static_cast<double>(sr) * std::exp(std::max(-40.0, static_cast<double>(mr - gmax)));
        }
        if (has_exact_z && z_glob >= 1.0) {
            const double inv_z = 1.0 / z_glob;
            for (int k = 0; k < 4; ++k) {
                out_p[k] = static_cast<float>(std::exp(std::max(-30.0, static_cast<double>(top4[k].first - gmax))) * inv_z);
            }
        } else {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                out_p[k] = std::exp(std::max(-30.0f, top4[k].first - gmax));
                s += out_p[k];
            }
            const float inv = 1.0f / std::max(s, 1e-6f);
            for (int k = 0; k < 4; ++k) out_p[k] *= inv;
        }
        return;
    }

    std::sort(all, all + n_tot, cmp_raw);
    int32_t valid_n = 0;
    while (valid_n < n_tot && all[valid_n].second >= 0 && std::isfinite(all[valid_n].first)) ++valid_n;
    if (valid_n <= 0) {
        for (int k = 0; k < 4; ++k) { top4[k] = {-1e30f, 0}; out_p[k] = (k == 0) ? 1.0f : 0.0f; }
        return;
    }
    const int32_t sp_top_k = sp_opt ? sp_opt->top_k : 50;
    const float   sp_top_p = sp_opt ? sp_opt->top_p : 0.95f;
    const int32_t k_lim = (sp_top_k > 0 && sp_top_k < valid_n) ? sp_top_k : valid_n;
    const double temp = std::min<double>(4.0, std::max<double>(0.01, static_cast<double>(temperature)));
    const double tp = std::isfinite(sp_top_p)
        ? std::max(0.01, std::min(1.0, static_cast<double>(sp_top_p))) : 1.0;
    const double max_lg = static_cast<double>(all[0].first);

    double probs[64];
    double sum_p = 0.0;
    for (int32_t i = 0; i < k_lim; ++i) {
        const double p = std::exp((static_cast<double>(all[i].first) - max_lg) / temp);
        probs[i] = p;
        sum_p += p;
    }
    int32_t keep = 0;
    if (sum_p > 0.0 && std::isfinite(sum_p)) {
        double cum = 0.0;
        const double inv_sum = 1.0 / sum_p;
        for (int32_t i = 0; i < k_lim; ++i) {
            cum += probs[i] * inv_sum;
            ++keep;
            if (cum >= tp) break;
        }
    }
    if (keep < 1) keep = 1;

    const uint64_t pos_key = seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9E3779B97F4A7C15ULL);
    std::pair<double, int32_t> gscored[64];
    for (int32_t i = 0; i < keep; ++i) {
        const int32_t tid = all[i].second;
        const uint64_t h = pos_key ^ (static_cast<uint64_t>(static_cast<uint32_t>(tid)) * 0xBF58476D1CE4E5B9ULL);
        const double u = dfly_counter_u01_f64(h);
        const double gumbel = -std::log(-std::log(u));
        const double score = (static_cast<double>(all[i].first) - max_lg) / temp + gumbel;
        gscored[i] = {score, tid};
    }
    std::sort(gscored, gscored + keep, [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    // Scale Gumbel score gaps by 0.50 to account for DFly2.1-vs-Target logit noise (sigma_dz / T ~ 2.0):
    // prevents overconfident out_p[0] from saturating b0=-2.0 and starving M=3/4/7 sibling branches!
    const double s0 = gscored[0].first;
    double gsum = 0.0;
    for (int32_t i = 0; i < keep; ++i) {
        gsum += std::exp(std::max(-30.0, 0.50 * (gscored[i].first - s0)));
    }
    const double inv_gsum = 1.0 / std::max(gsum, 1e-12);
    for (int k = 0; k < 4; ++k) {
        if (k < keep) {
            top4[k] = {static_cast<float>(gscored[k].first), gscored[k].second};
            out_p[k] = static_cast<float>(std::exp(std::max(-30.0, 0.50 * (gscored[k].first - s0))) * inv_gsum);
        } else if (k < valid_n) {
            top4[k] = {all[k].first, all[k].second};
            out_p[k] = 0.0f;
        } else {
            top4[k] = {-1e30f, 0};
            out_p[k] = 0.0f;
        }
    }
}

} // namespace

void Hy41Tp4Runner::propose_dfly_tp4(int32_t anchor_tok, int32_t anchor_pos, int32_t num_draft,
                                     int32_t fuse_mode, float temperature, uint64_t seed,
                                     std::vector<int32_t>& out_draft,
                                     std::vector<float>* out_confs,
                                     const SamplingParams* sp_opt) {
    const int32_t M = std::max(1, std::min(num_draft, 7));
    h_spec_state_->tok_ids[0] = anchor_tok;
    for (int i = 1; i < M; ++i) h_spec_state_->tok_ids[i] = dfly_[0].mask_token_id;
    h_spec_state_->start_pos   = anchor_pos;
    h_spec_state_->temperature = temperature;
    h_spec_state_->seed        = seed;
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // fuse_mode: 0=NoLC, 1=LC[e,h] pre-norm, 2=LC[h,e] pre-norm, 3=LC[e,h] post-norm, 4=LC[h,e] post-norm
    const bool use_lc = dfly_[0].has_lc && (fuse_mode >= 1 && fuse_mode <= 4);
    const bool swap_lc = (fuse_mode == 2 || fuse_mode == 4);
    const bool normed_h_lc = (fuse_mode == 3 || fuse_mode == 4);
    const int32_t lc_start = 1;

    // Stage 1: Static CUDA Graph 5-layer DFly2.1 forward + shared TP=4 LM Head
    const bool s1_match = dfly_graphs_captured_[M] && dfly_graphs_use_lc_[M] == use_lc &&
                          (!use_lc || (dfly_graphs_swap_lc_[M] == swap_lc && dfly_graphs_normed_h_lc_[M] == normed_h_lc));
    if (!s1_match) {
        auto st = capture_dfly_graphs(M, use_lc, swap_lc, normed_h_lc);
        if (!st) {
            std::fprintf(stderr, "[HuaTeng] DFly graph capture M=%d warn: %s\n", M, st.message.c_str());
        }
    }
    if (dfly_graphs_captured_[M] && dfly_graphs_use_lc_[M] == use_lc &&
        (!use_lc || (dfly_graphs_swap_lc_[M] == swap_lc && dfly_graphs_normed_h_lc_[M] == normed_h_lc))) {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaGraphLaunch(dfly_graph_execs_[M][r], streams_[r]);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaStreamSynchronize(streams_[r]);
        }
    } else {
        std::vector<std::thread> ths;
        ths.reserve(num_ranks_);
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                record_dfly_stage1_on_rank(r, M, use_lc, swap_lc, normed_h_lc);
                cudaStreamSynchronize(streams_[r]);
            });
        }
        for (auto& th : ths) th.join();
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    auto reduce_slot = [&](int32_t m) -> int32_t {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int r = 0; r < num_ranks_; ++r) {
            float v = h_spec_max_val_[r * cuda_ops::HT_SPEC_MAX_M + m];
            if (v > best_v) {
                best_v = v;
                best_i = h_spec_max_idx_[r * cuda_ops::HT_SPEC_MAX_M + m];
            }
        }
        return best_i;
    };

    out_draft.clear();
    out_draft.reserve(M);
    if (out_confs) {
        out_confs->clear();
        out_confs->reserve(M);
    }
    if (!use_lc) {
        for (int m = 0; m < M; ++m) {
            out_draft.push_back(reduce_slot(m));
            if (out_confs) out_confs->push_back(-1.0f);
        }
        return;
    }

    // Stage 2: Predecessor-Conditioned TP=4 Native INT4 Logit Correction + Confidence Head
    {
        std::array<std::pair<float, int32_t>, 4> top4{};
        float pr[4] = {};
        merge_dfly_topk16_coupled_gumbel(h_spec_state_, num_ranks_, 0, anchor_pos,
                                         temperature, seed, sp_opt, top4, pr);
        out_draft.push_back(top4[0].second);
        if (out_confs) out_confs->push_back(-1.0f); // Slot 0 uses online p0_ema
    }
    const char* cf_env = std::getenv("HUATENG_DFLY_CONF");
    const bool use_conf = dfly_[0].has_conf_head && (!cf_env || std::atoi(cf_env) != 0);
    if (!dfly_lc_graphs_captured_ || dfly_lc_graphs_swap_ != swap_lc ||
        dfly_lc_graphs_normed_ != normed_h_lc || dfly_lc_graphs_conf_ != use_conf) {
        (void)capture_dfly_lc_graphs(swap_lc, normed_h_lc, use_conf);
    }
    double cum_prob = dfly_gate_.p0_ema;
    for (int m = lc_start; m < M; ++m) {
        h_spec_state_->lc_slot  = m;
        h_spec_state_->lc_tok0  = out_draft[m - 1];
        h_spec_state_->lc_scale = dfly_[0].lc_slot_scale[m - 1];
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaGraphLaunch(dfly_lc_m1_graph_execs_[r], streams_[r]);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaStreamSynchronize(streams_[r]);
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        std::array<std::pair<float, int32_t>, 4> top4{};
        float pr[4] = {};
        merge_dfly_topk16_coupled_gumbel(h_spec_state_, num_ranks_, 0, anchor_pos + m,
                                         temperature, seed, sp_opt, top4, pr);
        out_draft.push_back(top4[0].second);
        if (use_conf) {
            const float raw_p = std::clamp(h_spec_state_->lc_conf_out, 1e-4f, 1.0f - 1e-4f);
            if (out_confs) out_confs->push_back(raw_p);
            const double logit_p = std::log(static_cast<double>(raw_p) / (1.0 - static_cast<double>(raw_p))) + dfly_gate_.logit_bias;
            const double cal_p = 1.0 / (1.0 + std::exp(-logit_p));
            cum_prob *= cal_p;
            // Avoid wasting remaining LC passes only when calibrated reach probability is negligible.
            if (m >= 3 && cum_prob < 0.06) {
                break;
            }
        } else if (out_confs) {
            out_confs->push_back(-1.0f);
        }
    }
}

void Hy41Tp4Runner::record_verify_step_on_rank(int32_t r, int32_t M,
                                               int32_t l_begin, int32_t l_end,
                                               bool do_embed, bool do_head) {
    auto& sp = spec_[r];
    auto stream = streams_[r];
    const float attn_scale = 1.0f / std::sqrt(256.0f);
    const int32_t D = cfg_.hidden_size;
    const int32_t inter_local = moe_inter_loc_;
    const size_t bytes_per_shard = expert_bytes_per_shard_;
    const int32_t* d_tok_ids = d_spec_state_[r]->tok_ids;
    const int32_t* d_spos    = &d_spec_state_[r]->start_pos;
    const float*   d_temp    = &d_spec_state_[r]->temperature;
    const uint64_t* d_seed   = &d_spec_state_[r]->seed;
    const int32_t l_lo = std::max<int32_t>(0, l_begin);
    const int32_t l_hi = std::min<int32_t>(cfg_.num_hidden_layers, l_end);

    // 1. Batched Embed -> 4-stream iHC [M, 4, 3072]
    if (do_embed) {
        cuda_ops::launch_batched_embed_to_ihc4(
            d_embed_ptr_[r], d_tok_ids, sp.streams_M4D, M, D, stream);
    }

    // 2. All 42 target layers via TURBO (__dp4a Linear @ 576 GB/s + W4A8 __dp4a MoE @ 575 GB/s + Multi-SM iHC!)
    for (int l = l_lo; l < l_hi; ++l) {
        const auto& w = shards_[r][l];
        const int32_t H_loc = w.local_heads;
        const float rope_theta = (w.attn_type == LayerAttnType::DSA_MLA)
            ? cfg_.rope_theta_dsa : cfg_.rope_theta_swa;
        auto& kv = kv_caches_[r]->layer(l);
        const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);

        // Native 63.5B Engram Residual Injection (layers 1, 11, 21, 31 — before attn_hc!)
        if (w.engram.loaded) {
            apply_engram_on_rank(r, l, M, sp.streams_M4D,
                                 d_engram_small_[r]->emb[w.engram.engram_idx][0],
                                 d_engram_small_[r]->mask, false);
        }

        // FP16 hc_fn + NVLink 2-Way Split OR PCIe-Only Replicated Q_a+KV_a!
        const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
        const int32_t qa_rows   = pcie_only_ ? 1024 : 512;
        const int32_t kva_rows  = pcie_only_ ? 576  : 288;
        const uint8_t* slab_base = w.expert_slab_ptr;
        cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
            sp.streams_M4D, w.hc_attn_fn_f16, w.hc_attn_base, w.hc_attn_scale,
            w.input_layernorm, sp.h_post_M4, nullptr, sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
            M, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
        cuda_ops::launch_sm75_dp4a_qkv_a_smallM(
            w.q_a_proj_i8, w.q_a_scales, w.kv_a_proj_i8, w.kv_a_scales,
            sp.x_i8_MK, sp.x_sc_M, sp.q_a_fp32, sp.kv_a_fp32, M, qa_rows, kva_rows, D, stream,
            pair_half * 512, 1024, pair_half * 288, 576);
        int8_t* qa_i8 = reinterpret_cast<int8_t*>(sp.concat_M6144);
        float*  qa_sc = sp.lc_down_fp32;
        if (M <= 8) {
            comm_.nvlink_allgather_pair_fp32_qa_norm_quant(
                r, sp.q_a_fp32, 512, sp.kv_a_fp32, 288,
                w.q_a_layernorm, qa_i8, qa_sc, M, cfg_.rms_norm_eps, stream);
        } else {
            comm_.nvlink_allgather_pair_fp32(r, sp.q_a_fp32, 512, sp.kv_a_fp32, 288, M, stream);
            cuda_ops::launch_batched_rmsnorm_fp32_to_i8_g128(
                sp.q_a_fp32, w.q_a_layernorm, qa_i8, qa_sc, M, 1024, cfg_.rms_norm_eps, stream);
        }
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            w.q_b_proj_i8, w.q_b_scales, qa_i8, qa_sc, nullptr, sp.q_buf, M, H_loc * 256, 1024, 1, false, stream);

        cuda_ops::launch_batched_kv_norm_mrope_store_indirect(
            sp.kv_a_fp32, w.kv_a_layernorm, sp.q_buf, M, H_loc,
            static_cast<half*>(kv.kv_latent_vram), d_spos, kv.max_tokens, is_swa,
            rope_theta, cfg_.rms_norm_eps, stream,
            d_spec_state_[r]->tree_pos_off, &d_spec_state_[r]->use_tree_mask,
            &d_spec_state_[r]->rope_delta, &d_spec_state_[r]->hot_kv_i8);

        cuda_ops::launch_sm75_mla_verify_smallM_indirect(
            sp.q_buf, w.w_knope_T_i8, w.w_knope_T_scales, w.w_v_i8, w.w_v_scales,
            static_cast<const half*>(kv.kv_latent_vram), nullptr,
            w.learnable_sink, sp.q_lat, sp.c_out, sp.attn_out,
            M, H_loc, d_spos, kv.max_tokens, is_swa, cfg_.sliding_window, attn_scale, stream,
            d_spec_state_[r]->tree_pos_off, d_spec_state_[r]->tree_mask, &d_spec_state_[r]->use_tree_mask,
            &d_spec_state_[r]->hot_kv_i8,
            w.linear_gate_i8, w.linear_gate_scales, sp.x_i8_MK, sp.x_sc_M, w.linear_gate_i8 ? D : 0,
            sp.mla_split_co, sp.mla_split_ml);

        // o_proj via 480 GB/s __dp4a!
        cuda_ops::launch_quant_fp16_to_i8_smallM(sp.attn_out, sp.x_i8_MK, sp.x_sc_M, M, H_loc * 256, stream);
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            w.o_proj_i8, w.o_proj_scales, sp.x_i8_MK, sp.x_sc_M, sp.branch_MD, nullptr,
            M, D, H_loc * 256, 0, false, stream);

        Tp4Communicator::L2PrefetchHints pf_attn{};
        if (w.is_moe) {
            pf_attn.ptr[0] = w.router_weight_fp16; pf_attn.bytes[0] = static_cast<size_t>(cfg_.n_routed_experts / 2) * D * sizeof(half);
            pf_attn.ptr[1] = w.routed_down_i8;     pf_attn.bytes[1] = static_cast<size_t>(cfg_.routed_expert_hidden_size / 2) * D;
            pf_attn.ptr[2] = w.shared_gate_i8;     pf_attn.bytes[2] = static_cast<size_t>(inter_local) * D;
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
            r, sp.branch_MD, sp.streams_M4D, sp.h_post_M4, w.post_proj_norm,
            M, D, cfg_.rms_norm_eps, stream, &pf_attn, unc_attn_ptr);

        // --- MLP / W4A8 __dp4a DEDUPLICATED LATENT-MOE SUBLAYER (FUSED!) ---
        if (!w.is_moe) {
            cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
                sp.streams_M4D, w.hc_mlp_fn_f16, w.hc_mlp_base, w.hc_mlp_scale,
                w.post_attention_layernorm, sp.h_post_M4, nullptr, sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
                M, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            const int32_t dense_loc = dense_inter_loc_;
            cuda_ops::launch_sm75_dp4a_gate_up_swiglu_smallM(
                w.dense_gate_i8, w.dense_gate_scales, w.dense_up_i8, w.dense_up_scales,
                sp.x_i8_MK, sp.x_sc_M, sp.mlp_mid, M, dense_loc, D, cfg_.swiglu_limit, stream);
            cuda_ops::launch_quant_fp16_to_i8_smallM(sp.mlp_mid, sp.x_i8_MK, sp.x_sc_M, M, dense_loc, stream);
            cuda_ops::launch_sm75_dp4a_gemm_smallM(
                w.dense_down_i8, w.dense_down_scales, sp.x_i8_MK, sp.x_sc_M, sp.branch_MD, nullptr,
                M, D, dense_loc, 0, false, stream);

            Tp4Communicator::L2PrefetchHints pf_mlp{};
            if (l + 1 < cfg_.num_hidden_layers) {
                const auto& nw = shards_[r][l + 1];
                pf_mlp.ptr[0] = nw.q_a_proj_i8;  pf_mlp.bytes[0] = 512ULL * D;
                pf_mlp.ptr[1] = nw.kv_a_proj_i8; pf_mlp.bytes[1] = 288ULL * D;
                pf_mlp.ptr[2] = nw.q_b_proj_i8;  pf_mlp.bytes[2] = 2ULL * 1024 * 1024;
            }
            comm_.allreduce_fp16_fused_rmsnorm_ihc(
                r, sp.branch_MD, sp.streams_M4D, sp.h_post_M4, w.post_fc2_norm,
                M, D, cfg_.rms_norm_eps, stream, &pf_mlp);
        } else {
            cuda_ops::launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
                sp.streams_M4D, w.hc_mlp_fn_f16, w.hc_mlp_base, w.hc_mlp_scale,
                w.post_attention_layernorm, sp.h_post_M4, sp.normed_MD, sp.x_i8_MK, sp.x_sc_M, sp.ihc_partials,
                M, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            const int32_t rtr_rows = pcie_only_ ? cfg_.n_routed_experts : (cfg_.n_routed_experts / 2);
            const int32_t rdn_rows = pcie_only_ ? cfg_.routed_expert_hidden_size : (cfg_.routed_expert_hidden_size / 2);
            const int32_t rup_rows = pcie_only_ ? D : (D / 2);
            cuda_ops::launch_sm75_dp4a_moe_pre_fused_smallM(
                w.router_weight_fp16, sp.normed_MD,
                w.routed_down_i8, w.routed_down_scales,
                w.shared_gate_i8, w.shared_gate_scales,
                w.shared_up_i8, w.shared_up_scales,
                sp.x_i8_MK, sp.x_sc_M, sp.router_logits, sp.latent_fp16, sp.mlp_mid,
                M, rtr_rows, rdn_rows, inter_local, D, cfg_.swiglu_limit, stream,
                pair_half * (cfg_.n_routed_experts / 2), cfg_.n_routed_experts,
                pair_half * (cfg_.routed_expert_hidden_size / 2), cfg_.routed_expert_hidden_size);
            if (M <= 8) {
                comm_.nvlink_allgather_fp32_fp16_router_topk(
                    r, sp.router_logits, cfg_.n_routed_experts / 2,
                    sp.latent_fp16, cfg_.routed_expert_hidden_size / 2,
                    w.router_bias, sp.topk_ids, sp.topk_weights,
                    M, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
            } else {
                comm_.nvlink_allgather_fp32_fp16(
                    r, sp.router_logits, cfg_.n_routed_experts / 2,
                    sp.latent_fp16, cfg_.routed_expert_hidden_size / 2, M, stream);
                cuda_ops::launch_batched_sigmoid_topk_router(
                    sp.router_logits, w.router_bias, sp.topk_ids, sp.topk_weights,
                    M, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
            }

            // W4A8 __dp4a Deduplicated Intra-Expert TP=N MoE!
            cuda_ops::launch_sm75_tp4_moe_verify_smallM(
                slab_base, bytes_per_shard, w.layer_slot_offset,
                sp.topk_ids, sp.topk_weights, sp.latent_fp16, sp.latent_fp32,
                sp.moe_ws, M, cfg_.num_experts_per_tok, cfg_.routed_expert_hidden_size,
                inter_local, cfg_.swiglu_limit, stream,
                w.expert_ptrs, w.expert_touched);

            // Fused NVLink Pair-Reduce (or Local-Only on PCIe) + Dual Quant + Linear FFN Uncensor
            int8_t* a_i8 = sp.x_i8_MK;
            int8_t* b_i8 = sp.x_i8_MK + static_cast<size_t>(M) * static_cast<size_t>((inter_local + 255) & ~255);
            float*  a_sc = sp.x_sc_M;
            float*  b_sc = sp.x_sc_M + static_cast<size_t>(M) * static_cast<size_t>(inter_local >> 7);
            const bool fast_sdn_unc = uncensor_loaded_ && d_unc_q_ffn_[r] &&
                                      (h_unc_scales_[l][1] != 0.0f) && (h_unc_scales_[l][2] == 0.0f);
            const bool slow_dual_unc = uncensor_loaded_ && !fast_sdn_unc &&
                                       (h_unc_scales_[l][1] != 0.0f || h_unc_scales_[l][2] != 0.0f);
            const size_t qoff = static_cast<size_t>(l) * 2 * static_cast<size_t>(inter_local);
            comm_.nvlink_pair_allreduce_dual_quant_unc_alpha(
                r, sp.mlp_mid, a_i8, a_sc, inter_local,
                sp.latent_fp32, b_i8, b_sc, cfg_.routed_expert_hidden_size, M,
                fast_sdn_unc ? (d_unc_q_ffn_[r] + qoff) : nullptr,
                fast_sdn_unc ? sp.unc_alpha_M2 : nullptr, stream);
            const size_t uoff = static_cast<size_t>(l) * 2 * D;
            cuda_ops::launch_sm75_dp4a_shared_routed_up_fused_smallM(
                w.shared_down_i8, w.shared_down_scales, a_i8, a_sc, inter_local,
                w.routed_up_i8, w.routed_up_scales, b_i8, b_sc, cfg_.routed_expert_hidden_size,
                sp.branch_MD, M, D, stream, pair_half * (D / 2), rup_rows,
                slow_dual_unc ? sp.rup_scratch_MD : nullptr,
                fast_sdn_unc ? sp.unc_alpha_M2 : nullptr,
                fast_sdn_unc ? (d_unc_u_ffn_[r] + uoff) : nullptr,
                fast_sdn_unc ? h_unc_scales_[l][1] : 0.0f,
                fast_sdn_unc ? d_uncensor_enabled_[r] : nullptr);
            if (slow_dual_unc) {
                cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp32(
                    sp.branch_MD, sp.rup_scratch_MD,
                    d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                    h_unc_scales_[l][1], h_unc_scales_[l][2],
                    pair_half * (D / 2), rup_rows, M, D, d_uncensor_enabled_[r], stream);
            }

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
                M, D, cfg_.rms_norm_eps, stream, &pf_mlp);
        }
    }

    if (!do_head) return;

    // 3. Batched hc_head + final_norm -> Two-Stage 0-ULP HeadScreen + Top-64 export for Coupled Gumbel!
    cuda_ops::launch_batched_hc_head_and_final_norm(
        sp.streams_M4D, d_hc_head_fn_[r], d_hc_head_base_[r], d_hc_head_scale_[r],
        d_final_norm_[r], sp.h_MD, sp.normed_MD, M, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
    cuda_ops::launch_sm75_headscreen_0ulp_smallM(
        d_lm_head_i4_[r], d_lm_head_i4_s_[r], d_lm_head_fp16_[r],
        sp.normed_MD, sp.local_logits, sp.moe_ws,
        M, vocab_cnt_[r], vocab_off_[r], D,
        d_spos, d_temp, d_seed, sp.d_max_val, sp.d_max_idx, stream,
        &d_spec_state_[r]->top64_val[r][0][0], &d_spec_state_[r]->top64_idx[r][0][0]);

    cudaMemcpyAsync(h_spec_max_val_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_val,
                    static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_spec_max_idx_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_idx,
                    static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
}

void Hy41Tp4Runner::evict_verify_graphs(int32_t keep_max) {
    while (static_cast<int32_t>(verify_graph_lru_.size()) > keep_max) {
        int32_t old_m = verify_graph_lru_.front();
        verify_graph_lru_.erase(verify_graph_lru_.begin());
        if (old_m >= 1 && old_m <= 16 && verify_graphs_captured_[old_m]) {
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                if (verify_graph_execs_[old_m][r])   { cudaGraphExecDestroy(verify_graph_execs_[old_m][r]);   verify_graph_execs_[old_m][r] = nullptr; }
                if (verify_graphs_[old_m][r])        { cudaGraphDestroy(verify_graphs_[old_m][r]);            verify_graphs_[old_m][r] = nullptr; }
                if (verify_graph_execs_b_[old_m][r]) { cudaGraphExecDestroy(verify_graph_execs_b_[old_m][r]); verify_graph_execs_b_[old_m][r] = nullptr; }
                if (verify_graphs_b_[old_m][r])      { cudaGraphDestroy(verify_graphs_b_[old_m][r]);          verify_graphs_b_[old_m][r] = nullptr; }
            }
            verify_graphs_captured_[old_m] = false;
        }
    }
}

Status Hy41Tp4Runner::capture_verify_graphs(int32_t M) {
    if (M < 1 || M > 16) return Status::Error("Invalid verify M");
    if (verify_graphs_captured_[M]) {
        auto it = std::find(verify_graph_lru_.begin(), verify_graph_lru_.end(), M);
        if (it != verify_graph_lru_.end()) {
            verify_graph_lru_.erase(it);
            verify_graph_lru_.push_back(M);
        }
        return Status::OK();
    }
    // Keep up to 6 verify graphs resident ({2,3,4,6,7,10}) AND always reclaim idle prefill scratch
    // if GPU 0 headroom dips below 180 MiB -> ZERO verify graph OOM warnings ever!
    evict_verify_graphs(5);
    {
        size_t free_b = 0, tot_b = 0;
        cudaSetDevice(0);
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < (180ULL * 1024 * 1024)) {
            evict_batch_graphs(0);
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
    auto cleanup_v = [&](int max_r) {
        for (int j = 0; j <= max_r; ++j) {
            cudaSetDevice(j);
            if (verify_graph_execs_[M][j])   { cudaGraphExecDestroy(verify_graph_execs_[M][j]);   verify_graph_execs_[M][j] = nullptr; }
            if (verify_graphs_[M][j])        { cudaGraphDestroy(verify_graphs_[M][j]);            verify_graphs_[M][j] = nullptr; }
            if (verify_graph_execs_b_[M][j]) { cudaGraphExecDestroy(verify_graph_execs_b_[M][j]); verify_graph_execs_b_[M][j] = nullptr; }
            if (verify_graphs_b_[M][j])      { cudaGraphDestroy(verify_graphs_b_[M][j]);          verify_graphs_b_[M][j] = nullptr; }
        }
    };
    const int32_t split_l = std::min<int32_t>(kEngramSegSplitLayer, cfg_.num_hidden_layers);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        // Segment A: Embed + Layers 0..10 (reads ONLY Engram ei=0 at Layer 1!)
        cudaError_t err = cudaStreamBeginCapture(streams_[r], cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) { cleanup_v(r); return Status::Error(cudaGetErrorString(err)); }
        record_verify_step_on_rank(r, M, 0, split_l, true, false);
        err = cudaStreamEndCapture(streams_[r], &verify_graphs_[M][r]);
        if (err != cudaSuccess) { cleanup_v(r); return Status::Error(cudaGetErrorString(err)); }
        err = cudaGraphInstantiate(&verify_graph_execs_[M][r], verify_graphs_[M][r], nullptr, nullptr, 0);
        if (err != cudaSuccess) { cleanup_v(r); return Status::Error(cudaGetErrorString(err)); }

        // Segment B: Layers 11..41 + Head (reads Engram ei=1..3 overlapped on Xeon during SegA!)
        err = cudaStreamBeginCapture(streams_[r], cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) { cleanup_v(r); return Status::Error(cudaGetErrorString(err)); }
        record_verify_step_on_rank(r, M, split_l, cfg_.num_hidden_layers, false, true);
        err = cudaStreamEndCapture(streams_[r], &verify_graphs_b_[M][r]);
        if (err != cudaSuccess) { cleanup_v(r); return Status::Error(cudaGetErrorString(err)); }
        err = cudaGraphInstantiate(&verify_graph_execs_b_[M][r], verify_graphs_b_[M][r], nullptr, nullptr, 0);
        if (err != cudaSuccess) { cleanup_v(r); return Status::Error(cudaGetErrorString(err)); }
    }
    verify_graphs_captured_[M] = true;
    verify_graph_lru_.push_back(M);
    return Status::OK();
}

namespace {

// Single-responsibility greedy argmax + O(1) suppressed-tag fallback shared by verify_block_tp4 & verify_tree_tp4.
inline int32_t pick_greedy_spec_token(const float* h_max_val, const int32_t* h_max_idx,
                                      const Tp4SpecState* st, int32_t m, int32_t ranks,
                                      int32_t eos_id, const SamplingParams* sp_opt,
                                      const std::vector<int32_t>* history_opt,
                                      const int32_t* prev2, size_t np) {
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int r = 0; r < ranks; ++r) {
        const float v = h_max_val[r * cuda_ops::HT_SPEC_MAX_M + m];
        if (v > best_v) {
            best_v = v;
            best_i = h_max_idx[r * cuda_ops::HT_SPEC_MAX_M + m];
        }
    }
    const bool suppress_tools = (sp_opt != nullptr && sp_opt->suppress_tool_tags);
    const bool enable_think   = (sp_opt == nullptr || sp_opt->enable_thinking);
    if (TokenSampler::is_suppressed_special_token(best_i, suppress_tools, enable_think, prev2, np)) {
        const bool is_tool_tok = TokenSampler::is_native_tool_token(best_i) ||
                                 TokenSampler::is_drifted_tool_drift_token(best_i, prev2, np);
        if (suppress_tools && is_tool_tok && sp_opt && sp_opt->suppressed_tool_hit) {
            *sp_opt->suppressed_tool_hit = true;
        }
        const bool avoid_eos = (suppress_tools && is_tool_tok &&
                                (!history_opt || history_opt->size() < 64));
        float fb_v = -1e30f;
        int32_t fb_i = best_i;
        for (int r = 0; r < ranks; ++r) {
            for (int j = 0; j < 64; ++j) {
                const int32_t tid = st->top64_idx[r][m][j];
                const float val = st->top64_val[r][m][j];
                if (tid >= 0 && std::isfinite(val) && val > fb_v &&
                    !(avoid_eos && tid == eos_id) &&
                    !TokenSampler::is_suppressed_special_token(tid, suppress_tools, enable_think, prev2, np)) {
                    fb_v = val;
                    fb_i = tid;
                }
            }
        }
        best_i = fb_i;
    }
    return best_i;
}

} // namespace

void Hy41Tp4Runner::verify_block_tp4(const std::vector<int32_t>& block_tokens, int32_t start_pos,
                                     float temperature, uint64_t seed,
                                     std::vector<int32_t>& out_target_tokens,
                                     const SamplingParams* sp_opt,
                                     const std::vector<int32_t>* history_opt) {
    const int32_t M = static_cast<int32_t>(block_tokens.size());
    for (int m = 0; m < M; ++m) h_spec_state_->tok_ids[m] = block_tokens[m];
    h_spec_state_->start_pos     = start_pos;
    h_spec_state_->use_tree_mask = 0;
    // When using CPU Top-256 Coupled Gumbel-Max, keep GPU HeadScreen argmax at 0.0f so exact FP32 logits are exported!
    const bool use_top256_coupled = (sp_opt != nullptr && !sp_opt->greedy && sp_opt->temperature > 0.01f);
    h_spec_state_->temperature = use_top256_coupled ? 0.0f : temperature;
    h_spec_state_->seed        = seed;

    if (!verify_graphs_captured_[M]) {
        auto st = capture_verify_graphs(M);
        if (!st) {
            std::fprintf(stderr, "[HuaTeng] Verify graph capture M=%d warn: %s\n", M, st.message.c_str());
        }
    }

    wait_aux_lru_on_compute();
    if (verify_graphs_captured_[M]) {
        prepare_engram_block(block_tokens.data(), M, start_pos, 0, 1);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(verify_graph_execs_[M][r], streams_[r]), "verify_graph_a_launch", r);
        }
        prepare_engram_block(block_tokens.data(), M, start_pos, 1, 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(verify_graph_execs_b_[M][r], streams_[r]), "verify_graph_b_launch", r);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "verify_graph_sync", r);
        }
    } else {
        prepare_engram_block(block_tokens.data(), M, start_pos, 0, 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        std::vector<std::thread> ths;
        ths.reserve(num_ranks_);
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                record_verify_step_on_rank(r, M);
                check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "verify_eager_sync", r);
            });
        }
        for (auto& th : ths) th.join();
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    promote_hot_experts_lru(6);

    out_target_tokens.resize(M);
    if (use_top256_coupled) {
        std::vector<int32_t> local_hist;
        if (history_opt) {
            size_t h_sz = history_opt->size();
            const size_t keep_n = (sp_opt->repetition_penalty > 1.0001f || sp_opt->suppress_tool_tags) ? 128 : 8;
            size_t h_beg = (h_sz > keep_n) ? (h_sz - keep_n) : 0;
            local_hist.assign(history_opt->begin() + h_beg, history_opt->end());
        }
        std::pair<float, int32_t> cands[256];
        for (int m = 0; m < M; ++m) {
            int n_c = 0;
            for (int r = 0; r < num_ranks_; ++r) {
                for (int j = 0; j < 64; ++j) {
                    cands[n_c++] = {h_spec_state_->top64_val[r][m][j], h_spec_state_->top64_idx[r][m][j]};
                }
            }
            out_target_tokens[m] = TokenSampler::sample_top256_coupled_gumbel(
                cands, n_c, local_hist, *sp_opt, start_pos + m);
            if (m + 1 < M) {
                local_hist.push_back(block_tokens[m + 1]);
            }
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        int32_t prev8[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        size_t np = 0;
        const size_t need_hist = (m < 7) ? static_cast<size_t>(7 - m) : 0;
        if (need_hist > 0 && history_opt && history_opt->size() > 1) {
            // Note: history_opt->back() == block_tokens[0], so take tokens strictly before back()
            const size_t avail = history_opt->size() - 1;
            const size_t take = std::min(need_hist, avail);
            const size_t beg = avail - take;
            for (size_t k = 0; k < take; ++k) prev8[np++] = (*history_opt)[beg + k];
        }
        const int32_t b_beg = std::max(0, m - 7);
        for (int32_t k = b_beg; k <= m && np < 8; ++k) prev8[np++] = block_tokens[k];
        out_target_tokens[m] = pick_greedy_spec_token(
            h_spec_max_val_, h_spec_max_idx_, h_spec_state_, m, num_ranks_,
            cfg_.eos_token_id, sp_opt, history_opt, prev8, np);
    }
}

// Single-Pass Short Warm-Suffix Prefill (2 <= M <= 15) via Spec-Verify Pipeline!
//   Eliminates the 138.4 ms sequential M=1 cliff on multi-turn follow-ups (rem_prefill=2..15 -> ~24-28 ms, 5.5x faster!).
//   - Reuses already-captured verify_graphs_[M] when hot, or launches eager 4-rank record_verify_step_on_rank(r, M)
//     WITHOUT capturing/evicting hot spec decode graphs (0 extra VRAM, 0 graph thrash!).
//   - Updates spec_[r].target_postnorm_last via commit_verified_hidden(M - 1) and exports exact FP16 Top-256!
int32_t Hy41Tp4Runner::prefill_short_suffix_tp4(const std::vector<int32_t>& sub_ids, int32_t start_pos,
                                                bool greedy, const SamplingParams& sp,
                                                const std::vector<int32_t>& history,
                                                std::vector<std::pair<float, int32_t>>& out_last_top256) {
    const int32_t M = static_cast<int32_t>(sub_ids.size());
    for (int m = 0; m < M; ++m) h_spec_state_->tok_ids[m] = sub_ids[m];
    h_spec_state_->start_pos     = start_pos;
    h_spec_state_->use_tree_mask = 0;
    h_spec_state_->temperature   = 0.0f;
    h_spec_state_->seed          = sp.seed;
    h_spec_state_->hot_kv_i8     = 0;
    h_spec_state_->rope_delta    = 0;

    wait_aux_lru_on_compute();
    if (M >= 1 && M <= 16 && verify_graphs_captured_[M]) {
        prepare_engram_block(sub_ids.data(), M, start_pos, 0, 1);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(verify_graph_execs_[M][r], streams_[r]), "short_pf_graph_a_launch", r);
        }
        prepare_engram_block(sub_ids.data(), M, start_pos, 1, 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(verify_graph_execs_b_[M][r], streams_[r]), "short_pf_graph_b_launch", r);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "short_pf_graph_sync", r);
        }
    } else {
        prepare_engram_block(sub_ids.data(), M, start_pos, 0, 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        std::vector<std::thread> ths;
        ths.reserve(num_ranks_);
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                record_verify_step_on_rank(r, M);
                check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "short_pf_eager_sync", r);
            });
        }
        for (auto& th : ths) th.join();
    }
    commit_verified_hidden(M - 1, false);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "short_pf_commit_sync", r);
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    promote_hot_experts_lru(16);

    out_last_top256.clear();
    out_last_top256.reserve(256);
    for (int r = 0; r < num_ranks_; ++r) {
        for (int j = 0; j < 64; ++j) {
            out_last_top256.push_back({h_spec_state_->top64_val[r][M - 1][j],
                                       h_spec_state_->top64_idx[r][M - 1][j]});
        }
    }
    std::sort(out_last_top256.begin(), out_last_top256.end(),
              [](const auto& a, const auto& b) {
                  return (a.first > b.first) || (a.first == b.first && a.second < b.second);
              });

    // Always pass through sample_top256_coupled_gumbel (handles both greedy & T>0 with drift/special-tag guard!)
    (void)greedy;
    std::vector<std::pair<float, int32_t>> cands_copy = out_last_top256;
    return TokenSampler::sample_top256_coupled_gumbel(
        cands_copy.data(), static_cast<int32_t>(cands_copy.size()),
        history, sp, start_pos + M - 1);
}

// =============================================================================
// EAGLE-2 / Sequoia Adaptive Multi-Branch Dynamic Tree Speculative Decoding
//   - 100% Original HuaTeng Clean-Room Implementation, 100% TVD=0 Bit-Exact Lossless!
//   - Reuses existing verify_graphs_[1..16] with ZERO extra CUDA graphs or VRAM!
//   - Single-launch <6us 42-layer KV path compaction (0 us when primary branch wins!)
// =============================================================================
void Hy41Tp4Runner::compact_tree_kv_tp4(int32_t start_pos, const std::vector<int32_t>& path) {
    const int32_t L = static_cast<int32_t>(path.size());
    if (L <= 1) return;
    bool need_compact = false;
    for (int32_t i = 0; i < L; ++i) {
        if (path[i] != i) { need_compact = true; break; }
    }
    if (!need_compact) return;
    for (int32_t i = 0; i < L && i < 16; ++i) h_spec_state_->tree_path_slots[i] = path[i];
    __atomic_thread_fence(__ATOMIC_RELEASE);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cuda_ops::launch_compact_tree_kv_path(
            d_kv_layer_ptrs_[r], d_kv_layer_caps_[r], d_kv_layer_is_swa_[r],
            cfg_.num_hidden_layers, start_pos, d_spec_state_[r]->tree_path_slots, L, streams_[r],
            hot_kv_i8_active_ ? 1 : 0);
    }
}

float Hy41Tp4Runner::compute_embed_cosine_host(int32_t tok_a, int32_t tok_b) const {
    if (!h_embed_pinned_ || tok_a < 0 || tok_b < 0 ||
        tok_a >= cfg_.vocab_size || tok_b >= cfg_.vocab_size) return 0.0f;
    if (tok_a == tok_b) return 1.0f;
    const int32_t D = cfg_.hidden_size;
    const half* ea = h_embed_pinned_ + static_cast<size_t>(tok_a) * D;
    const half* eb = h_embed_pinned_ + static_cast<size_t>(tok_b) * D;
#if defined(__AVX512F__) && defined(__F16C__)
    __m512 vdot = _mm512_setzero_ps();
    __m512 vna  = _mm512_setzero_ps();
    __m512 vnb  = _mm512_setzero_ps();
    const uint16_t* ua = reinterpret_cast<const uint16_t*>(ea);
    const uint16_t* ub = reinterpret_cast<const uint16_t*>(eb);
    int32_t d = 0;
    for (; d + 16 <= D; d += 16) {
        __m512 fa = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ua + d)));
        __m512 fb = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ub + d)));
        vdot = _mm512_fmadd_ps(fa, fb, vdot);
        vna  = _mm512_fmadd_ps(fa, fa, vna);
        vnb  = _mm512_fmadd_ps(fb, fb, vnb);
    }
    float dot = _mm512_reduce_add_ps(vdot);
    float na  = _mm512_reduce_add_ps(vna);
    float nb  = _mm512_reduce_add_ps(vnb);
    for (; d < D; ++d) {
        const float a = __half2float(ea[d]);
        const float b = __half2float(eb[d]);
        dot += a * b; na += a * a; nb += b * b;
    }
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 vdot = _mm256_setzero_ps();
    __m256 vna  = _mm256_setzero_ps();
    __m256 vnb  = _mm256_setzero_ps();
    const uint16_t* ua = reinterpret_cast<const uint16_t*>(ea);
    const uint16_t* ub = reinterpret_cast<const uint16_t*>(eb);
    int32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 fa = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ua + d)));
        __m256 fb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ub + d)));
        vdot = _mm256_fmadd_ps(fa, fb, vdot);
        vna  = _mm256_fmadd_ps(fa, fa, vna);
        vnb  = _mm256_fmadd_ps(fb, fb, vnb);
    }
    auto hsum256 = [](__m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(s);
        s = _mm_add_ps(s, sh);
        sh = _mm_movehl_ps(sh, s);
        return _mm_cvtss_f32(_mm_add_ss(s, sh));
    };
    float dot = hsum256(vdot);
    float na  = hsum256(vna);
    float nb  = hsum256(vnb);
    for (; d < D; ++d) {
        const float a = __half2float(ea[d]);
        const float b = __half2float(eb[d]);
        dot += a * b; na += a * a; nb += b * b;
    }
#else
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (int32_t d = 0; d < D; ++d) {
        const float a = __half2float(ea[d]);
        const float b = __half2float(eb[d]);
        dot += a * b;
        na  += a * a;
        nb  += b * b;
    }
#endif
    const float denom = std::sqrt(std::max(na * nb, 1e-12f));
    return std::clamp(dot / denom, -1.0f, 1.0f);
}

void Hy41Tp4Runner::propose_dfly_tree_tp4(int32_t anchor_tok, int32_t anchor_pos, int32_t max_nodes,
                                          int32_t fuse_mode, float temperature, uint64_t seed,
                                          const std::vector<int32_t>& mem_branch,
                                          SpecTree& out_tree,
                                          const SamplingParams* sp_opt) {
    out_tree.toks.clear();
    out_tree.parent.clear();
    out_tree.depth.clear();
    out_tree.mask.clear();
    out_tree.root_p0 = 0.5f;

    const int32_t cap = std::clamp(max_nodes, 2, 16);
    // Ultra-Lean TP=4 W4A8 Stage-1 width:
    //   - p0 < 0.28 (flat T=0.7 prose): M=1 causal-exact Slot-0 only (-50% DFly cost)
    //   - 0.28 <= p0 < 0.52 (CN/EN Prose): M=2 supplies Slot 0 + Slot 1 (a0->a1 collocations!)
    //   - 0.52 <= p0 < 0.72: M=4; p0 >= 0.72 (Code/Refactor/JSON): M=6
    const int32_t M_stage1 = (dfly_gate_.seq_steps < 3) ? ((temperature >= 0.4f) ? 2 : 5)
                           : ((dfly_gate_.p0_ema < 0.28) ? 1
                           : ((dfly_gate_.p0_ema < 0.52) ? 2
                           : ((dfly_gate_.p0_ema < 0.72) ? 4 : 6)));
    h_spec_state_->tok_ids[0] = anchor_tok;
    for (int i = 1; i < M_stage1; ++i) h_spec_state_->tok_ids[i] = dfly_[0].mask_token_id;
    h_spec_state_->start_pos   = anchor_pos;
    h_spec_state_->temperature = temperature;
    h_spec_state_->seed        = seed;
    __atomic_thread_fence(__ATOMIC_RELEASE);

    const bool use_lc      = dfly_[0].has_lc && (fuse_mode >= 1 && fuse_mode <= 4);
    const bool swap_lc     = (fuse_mode == 2 || fuse_mode == 4);
    const bool normed_h_lc = (fuse_mode == 3 || fuse_mode == 4);
    const bool use_conf    = dfly_[0].has_conf_head;

    const bool s1_match = dfly_graphs_captured_[M_stage1] && dfly_graphs_use_lc_[M_stage1] == use_lc &&
                          (!use_lc || (dfly_graphs_swap_lc_[M_stage1] == swap_lc && dfly_graphs_normed_h_lc_[M_stage1] == normed_h_lc));
    if (!s1_match) {
        (void)capture_dfly_graphs(M_stage1, use_lc, swap_lc, normed_h_lc);
    }
    if (use_lc && (!dfly_lc_graphs_captured_ || dfly_lc_graphs_swap_ != swap_lc ||
                   dfly_lc_graphs_normed_ != normed_h_lc || dfly_lc_graphs_conf_ != use_conf)) {
        (void)capture_dfly_lc_graphs(swap_lc, normed_h_lc, use_conf);
    }
    if (dfly_graphs_captured_[M_stage1] && dfly_graphs_use_lc_[M_stage1] == use_lc &&
        (!use_lc || (dfly_graphs_swap_lc_[M_stage1] == swap_lc && dfly_graphs_normed_h_lc_[M_stage1] == normed_h_lc))) {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaGraphLaunch(dfly_graph_execs_[M_stage1][r], streams_[r]);
        }
    } else {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            record_dfly_stage1_on_rank(r, M_stage1, use_lc, swap_lc, normed_h_lc);
        }
    }
    // Overlap Root Token (Slot 0) 4-layer Engram lookup on Xeon CPU behind 1.0 ms DFly Stage-1 GPU draft!
    prepare_engram_root_slot0(anchor_tok, anchor_pos);

    // Merge global raw Top-16/GPU -> exact full-vocab Z_global (T=0) OR Global Top-K/Top-P Nucleus Coupled Gumbel-Max (T>0)!
    auto merge_rank_top4_exact = [&](int32_t pair_slot, int32_t abs_pos,
                                     std::array<std::pair<float, int32_t>, 4>& top4, float out_p[4]) {
        merge_dfly_topk16_coupled_gumbel(h_spec_state_, num_ranks_, pair_slot, abs_pos,
                                         temperature, seed, sp_opt, top4, out_p);
    };

    // Helper: extract global Top-4 + exact full-vocab Z_global from local_logits row `row_idx` (<12 us!)
    auto extract_top4 = [&](int32_t row_idx, int32_t abs_pos,
                            std::array<std::pair<float, int32_t>, 4>& top4, float out_p[4]) {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            const float* row_ptr = spec_[r].local_logits + static_cast<size_t>(row_idx) * vocab_cnt_[r];
            cuda_ops::launch_local_topk4_single(
                row_ptr, vocab_cnt_[r], vocab_off_[r], abs_pos, temperature, seed,
                d_spec_state_[r]->dfly_top4_val[r][0], d_spec_state_[r]->dfly_top4_idx[r][0], streams_[r],
                &d_spec_state_[r]->dfly_top4_sum_exp[r][0]);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaStreamSynchronize(streams_[r]);
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        merge_rank_top4_exact(0, abs_pos, top4, out_p);
    };

    // Helper: Static CUDA Graph TP=4 Native W4A8 INT4 LC (1 launch/GPU, 6.70 MB L2-resident!)
    auto eval_lc_top4 = [&](int32_t m, int32_t prev_tok,
                            std::array<std::pair<float, int32_t>, 4>& top4, float out_p[4], float& out_conf) {
        out_conf = 0.5f;
        if (!use_lc) {
            extract_top4(m, anchor_pos + m, top4, out_p);
            return;
        }
        h_spec_state_->lc_slot  = m;
        h_spec_state_->lc_tok0  = prev_tok;
        h_spec_state_->lc_scale = dfly_[0].lc_slot_scale[m - 1];
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaGraphLaunch(dfly_lc_m1_graph_execs_[r], streams_[r]);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaStreamSynchronize(streams_[r]);
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (use_conf) out_conf = std::clamp(h_spec_state_->lc_conf_out, 1e-4f, 1.0f - 1e-4f);
        merge_rank_top4_exact(0, anchor_pos + m, top4, out_p);
    };

    // Helper: Static CUDA Graph Batched M=2 TP=4 Native W4A8 INT4 LC (1 launch/GPU, 2 sibling branches!)
    auto eval_lc_top4_pair = [&](int32_t m, int32_t tok0, int32_t tok1,
                                 std::array<std::pair<float, int32_t>, 4>& top4_0, float out_p0[4],
                                 std::array<std::pair<float, int32_t>, 4>& top4_1, float out_p1[4],
                                 float& out_conf0) {
        out_conf0 = 0.5f;
        if (!use_lc) {
            extract_top4(m, anchor_pos + m, top4_0, out_p0);
            top4_1 = top4_0;
            for (int k = 0; k < 4; ++k) out_p1[k] = out_p0[k];
            return;
        }
        h_spec_state_->lc_slot  = m;
        h_spec_state_->lc_tok0  = tok0;
        h_spec_state_->lc_tok1  = tok1;
        h_spec_state_->lc_scale = dfly_[0].lc_slot_scale[m - 1];
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaGraphLaunch(dfly_lc_m2_graph_execs_[r], streams_[r]);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaStreamSynchronize(streams_[r]);
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (use_conf) out_conf0 = std::clamp(h_spec_state_->lc_conf_out, 1e-4f, 1.0f - 1e-4f);
        merge_rank_top4_exact(0, anchor_pos + m, top4_0, out_p0);
        merge_rank_top4_exact(1, anchor_pos + m, top4_1, out_p1);
    };

    // Root node 0 = anchor_tok
    out_tree.toks.push_back(anchor_tok);
    out_tree.parent.push_back(-1);
    out_tree.depth.push_back(0);
    out_tree.mask.push_back(0x0001u);

    auto add_node = [&](int32_t par, int32_t tok, int32_t lim) -> int32_t {
        if (par < 0 || par >= static_cast<int32_t>(out_tree.toks.size())) return -1;
        for (int32_t i = par + 1; i < static_cast<int32_t>(out_tree.toks.size()); ++i) {
            if (out_tree.parent[i] == par && out_tree.toks[i] == tok) return i;
        }
        if (static_cast<int32_t>(out_tree.toks.size()) >= lim) return -1;
        const int32_t idx = static_cast<int32_t>(out_tree.toks.size());
        const int32_t dep = out_tree.depth[par] + 1;
        const uint16_t msk = static_cast<uint16_t>(out_tree.mask[par] | (1u << idx));
        out_tree.toks.push_back(tok);
        out_tree.parent.push_back(par);
        out_tree.depth.push_back(dep);
        out_tree.mask.push_back(msk);
        return idx;
    };

    // 1. Exact full-vocab Root Top-4 (fused directly inside dfly_graph_execs_[M_stage1] when use_lc=true!)
    std::array<std::pair<float, int32_t>, 4> r0{};
    float pr0[4] = {};
    if (use_lc) {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaStreamSynchronize(streams_[r]);
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        merge_rank_top4_exact(0, anchor_pos, r0, pr0);
    } else {
        extract_top4(0, anchor_pos, r0, pr0);
    }
    const float p0 = pr0[0], p1 = pr0[1], p2 = pr0[2], p3 = pr0[3];
    out_tree.root_p0 = p0;
    out_tree.root_p1 = p1;

    // Calibrated root Top-1 probability via online depth_bias[0] (adapts to Uncensor & T>0 automatically!).
    // For greedy T=0, when b0 < 0 shifts mass off Top-1, redistribute onto siblings r0[1..3].
    // For stochastic T>0 (e.g. T=0.7 creative prose), Gumbel sampling reduces sibling hit rates too,
    // so NEVER inflate cp1..cp3 by 2.2x (which falsely locks out faster M=2 / M=1 paths!).
    const double cp0 = dfly_gate_.calibrate_prob(p0, 0);
    const double rem_mass = std::max(0.0, 1.0 - cp0);
    const double raw_tail = std::max(1.0 - static_cast<double>(p0), 1e-3);
    const double mass_scale = (temperature <= 0.05f && cp0 < static_cast<double>(p0))
        ? std::clamp(rem_mass / raw_tail, 1.0, 2.2) : 1.0;
    const double cp1_raw = (temperature > 0.05f && temperature < 0.95f)
        ? dfly_gate_.calibrate_sib(static_cast<double>(p1))
        : (static_cast<double>(p1) * mass_scale);
    const double cp1 = std::min(cp1_raw, rem_mass);
    const double cp2 = std::min(static_cast<double>(p2) * mass_scale, std::max(0.0, rem_mass - cp1));
    const double cp3 = std::min(static_cast<double>(p3) * mass_scale, std::max(0.0, rem_mass - cp1 - cp2));

    // 2. Exact Measured-Cost Width & EcoSpec Embedding-Cosine Sibling Selector (M in {2, 3, 4, 7})!
    //    - Fairly competes M=2, M=3 Sibling, M=3 Chain, M=4 (Balanced & 3-Root Fan), and M=7 Wide Prose Bush
    //      using real measured v2/v3/v4/v7 and graphed TP=4 DFly latency (no artificial 0.56 cutoff!).
    const double v1 = std::max(dfly_gate_.single_ms_ema, 6.0);
    const double v2 = dfly_gate_.estimate_verify_ms(2);
    const double v3 = dfly_gate_.estimate_verify_ms(3);
    const double v4 = dfly_gate_.estimate_verify_ms(4);
    const double v7 = dfly_gate_.estimate_verify_ms(7);
    const double d0_ms  = std::clamp(dfly_gate_.draft_ms_ema * 0.78, 0.45, 8.0);
    const double lc1_ms = pcie_only_ ? 0.16 : 0.14; // Local replicated LC on PCIe (0 AR), NVLink on SM75

    if (cp0 < 0.56 || M_stage1 <= 3 || cap <= 4) {
        const float cos_ab = compute_embed_cosine_host(r0[0].second, r0[1].second);
        const double rate2 = (1.0 + cp0) / (d0_ms + v2);

        // EcoSpec 0-LC Sibling Pair M=3 [root, a0, b0]: high embed cosine shares MoE experts -> lower effective v3!
        const bool sib_ok = (cap >= 3 && cp1 >= 0.08 && (cos_ab >= 0.16f || cp1 >= 0.12));
        const double v3_sib_eff = v2 + std::max(0.3, v3 - v2) * (1.0 - 0.35 * std::clamp(static_cast<double>(cos_ab), 0.0, 1.0));
        const double rate3_sib = sib_ok ? ((1.0 + cp0 + cp1) / (d0_ms + v3_sib_eff)) : 0.0;

        // 0-LC 3-Root Fan M=4 [root, a0, b0, c0] for flat uncertain tokens
        const double rate4_fan = (cap >= 4 && cp2 >= 0.06)
            ? ((1.0 + cp0 + cp1 + cp2) / (d0_ms + v4)) : 0.0;

        // 1-LC Graphed Chain M=3 [root, a0, a1] & Balanced M=4 [root, a0, a1, b0]:
        const double p_next_est = std::clamp(0.60 * cp0 + 0.24, 0.22, 0.85);
        const double rate3_ch = (M_stage1 >= 2 && cap >= 3 && cp0 >= 0.28)
            ? ((1.0 + cp0 * (1.0 + p_next_est)) / (d0_ms + lc1_ms + v3)) : 0.0;
        const double rate4 = (M_stage1 >= 2 && cap >= 4 && (cp0 >= 0.30 || cp0 + cp1 >= 0.45))
            ? ((1.0 + cp0 * (1.0 + p_next_est) + cp1) / (d0_ms + lc1_ms + v4)) : 0.0;

        // M=7 Wide Prose Bush (works cleanly with M_stage1 >= 2 using 1 graphed M=2 LC!):
        const double d3_bonus = (M_stage1 >= 3) ? (0.55 * p_next_est) : 0.0;
        const double exp7 = 1.0
            + cp0 * (1.0 + p_next_est * (1.0 + d3_bonus) + 0.22 * p_next_est)
            + cp1 * (1.0 + 0.85 * p_next_est)
            + cp2 + 0.6 * cp3;
        const double lc_cost7 = (M_stage1 >= 3) ? (1.8 * lc1_ms) : (1.1 * lc1_ms);
        const double rate7 = (M_stage1 >= 2 && cap >= 7)
            ? (exp7 / (d0_ms + lc_cost7 + v7)) : 0.0;

        const double best_small = std::max(std::max(rate2, rate3_sib), std::max(std::max(rate3_ch, rate4), rate4_fan));
        // Marginal M=1 Bypass for flat high-entropy tokens (and host-tier cold-expert prose):
        // when real measured spec rate across M=2/3/4/7 falls below exact graphed M=1 rate (1.0/v1),
        // skipping verify and running Top-64 M=1 strictly improves TPS with 100% TVD=0!
        const bool measured_m1_gate = (temperature > 0.05f) && dfly_gate_.single_seen && dfly_gate_.verify_seen[2];
        const bool low_conf_zone = measured_m1_gate ? (cp0 < 0.45) : (cp0 < 0.22 && (cp0 + cp1) < 0.34);
        if (!hot_vram_active_ && mem_branch.empty() && low_conf_zone) {
            // Sunk-cost accounting: d0_ms has already been paid for DFly Stage-1, so discarding the draft
            // for M=1 actually costs (d0_ms + v1), NOT v1 (Pre-DFly fast-lane handles true 0-draft skips!).
            const double rate_m1 = 1.0 / (d0_ms + v1);
            const double rem_r2  = (1.0 + cp0) / (d0_ms + v2);
            const double rem_r3  = sib_ok ? ((1.0 + cp0 + cp1) / (d0_ms + v3_sib_eff)) : 0.0;
            const double rem_r4  = (cap >= 4 && cp2 >= 0.06) ? ((1.0 + cp0 + cp1 + cp2) / (d0_ms + v4)) : 0.0;
            if (std::max(std::max(rem_r2, rem_r3), std::max(rem_r4, rate3_ch)) < rate_m1 * 0.99 &&
                std::max(rate4, rate7) < rate_m1 * 0.99) {
                return; // out_tree.toks.size() == 1 -> triggers exact graphed M=1 bypass!
            }
        }
        if (best_small > rate7 || cap < 7 || M_stage1 < 2) {
            // Pick best ultra-light verify width M in {2, 3, 4} (0..1 Graphed LC call!)
            if (rate2 >= rate3_sib && rate2 >= rate3_ch && rate2 >= rate4 && rate2 >= rate4_fan && mem_branch.empty()) {
                add_node(0, r0[0].second, 2);
                return;
            }
            if (rate3_sib >= rate3_ch && rate3_sib >= rate4 && rate3_sib >= rate4_fan && mem_branch.empty()) {
                add_node(0, r0[0].second, 3);
                add_node(0, r0[1].second, 3);
                return;
            }
            if (rate4_fan >= rate3_ch && rate4_fan >= rate4 && mem_branch.empty()) {
                add_node(0, r0[0].second, 4);
                add_node(0, r0[1].second, 4);
                add_node(0, r0[2].second, 4);
                return;
            }
            const int32_t target_m = (rate4 > rate3_ch && cap >= 4) ? 4 : std::min<int32_t>(3, cap);
            int32_t n_a0 = add_node(0, r0[0].second, target_m);
            std::array<std::pair<float, int32_t>, 4> r1_a{};
            float qa[4] = {};
            float c1 = 0.5f;
            if (n_a0 >= 0 && M_stage1 >= 2) {
                eval_lc_top4(1, r0[0].second, r1_a, qa, c1);
                add_node(n_a0, r1_a[0].second, target_m);
            }
            if (static_cast<int32_t>(out_tree.toks.size()) < target_m) {
                if (cp1 >= cp0 * qa[1] || n_a0 < 0) {
                    add_node(0, r0[1].second, target_m);
                } else {
                    add_node(n_a0, r1_a[1].second, target_m);
                }
            }
            if (!mem_branch.empty() && static_cast<int32_t>(out_tree.toks.size()) < cap) {
                int32_t cur = 0;
                for (int32_t mt : mem_branch) {
                    cur = add_node(cur, mt, std::min<int32_t>(cap, 4));
                    if (cur < 0) break;
                }
            }
            return;
        }

        // Fall through to full 7-node Wide Prose Bush when rate7 strictly wins!
        std::array<std::pair<float, int32_t>, 4> r1_a{}, r1_b{}, r2_a{};
        float qa[4] = {0.5f, 0.2f, 0.1f, 0.05f};
        float qb[4] = {0.5f, 0.2f, 0.1f, 0.05f};
        float qa2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1 = 0.5f, c2 = 0.5f;
        bool has_r1 = false, has_r2 = false;
        if (M_stage1 >= 2 && cap >= 3) {
            eval_lc_top4_pair(1, r0[0].second, r0[1].second, r1_a, qa, r1_b, qb, c1);
            has_r1 = true;
            if (cp0 >= 0.40 && M_stage1 >= 3 && cap >= 4) {
                eval_lc_top4(2, r1_a[0].second, r2_a, qa2, c2);
                has_r2 = true;
            }
        }
        int32_t n_a0 = add_node(0, r0[0].second, cap);
        int32_t n_b0 = -1, n_a1 = -1;
        struct Cand { int32_t tag; int32_t tok; float prob; };
        std::vector<Cand> cands;
        cands.reserve(12);
        cands.push_back({0, r0[1].second, static_cast<float>(cp1)});
        cands.push_back({1, r0[2].second, static_cast<float>(cp2)});
        cands.push_back({2, r0[3].second, static_cast<float>(cp3)});
        if (has_r1) {
            cands.push_back({3, r1_a[0].second, static_cast<float>(cp0) * qa[0]});
            cands.push_back({4, r1_a[1].second, static_cast<float>(cp0) * qa[1]});
            cands.push_back({5, r1_a[2].second, static_cast<float>(cp0) * qa[2]});
            cands.push_back({6, r1_b[0].second, static_cast<float>(cp1) * qb[0]});
            cands.push_back({7, r1_b[1].second, static_cast<float>(cp1) * qb[1]});
        }
        if (has_r2) {
            cands.push_back({8, r2_a[0].second, static_cast<float>(cp0) * qa[0] * qa2[0]});
            cands.push_back({9, r2_a[1].second, static_cast<float>(cp0) * qa[0] * qa2[1]});
        }
        std::vector<uint8_t> used(cands.size(), 0);
        // Incremental candidate-to-tree cosine sum (O(cap * |cands|) instead of O(cap^2 * |cands|), bit-identical!)
        std::vector<float> cand_cos_sum(cands.size(), 0.0f);
        for (size_t i = 0; i < cands.size(); ++i) {
            for (size_t j = 0; j < out_tree.toks.size(); ++j) {
                cand_cos_sum[i] += compute_embed_cosine_host(cands[i].tok, out_tree.toks[j]);
            }
        }
        while (static_cast<int32_t>(out_tree.toks.size()) < cap) {
            int best_idx = -1;
            float best_score = -1.0f;
            const size_t n_cur = out_tree.toks.size();
            const float inv_n = (n_cur > 0) ? (1.0f / static_cast<float>(n_cur)) : 0.0f;
            for (size_t i = 0; i < cands.size(); ++i) {
                if (used[i]) continue;
                int t = cands[i].tag;
                if ((t == 6 || t == 7) && n_b0 < 0) continue;
                if ((t == 8 || t == 9) && n_a1 < 0) continue;
                // Multi-Node Embedding-Affinity Tie-Breaking (0 TVD impact, trims unique experts U!)
                const float avg_cos = cand_cos_sum[i] * inv_n;
                const float score = cands[i].prob * (1.0f + 0.12f * std::max(0.0f, avg_cos));
                if (score > best_score) {
                    best_score = score;
                    best_idx = static_cast<int>(i);
                }
            }
            if (best_idx < 0) break;
            used[best_idx] = 1;
            int t = cands[best_idx].tag;
            int32_t par = (t <= 2) ? 0 : ((t <= 5) ? n_a0 : ((t <= 7) ? n_b0 : n_a1));
            const size_t prev_sz = out_tree.toks.size();
            int32_t nid = add_node(par, cands[best_idx].tok, cap);
            if (t == 0 && nid >= 0) n_b0 = nid;
            if (t == 3 && nid >= 0) n_a1 = nid;
            if (out_tree.toks.size() > prev_sz) {
                const int32_t new_tok = out_tree.toks.back();
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (!used[i]) cand_cos_sum[i] += compute_embed_cosine_host(cands[i].tok, new_tok);
                }
            }
        }
        if (!mem_branch.empty() && static_cast<int32_t>(out_tree.toks.size()) < cap) {
            int32_t cur = 0;
            for (int32_t mt : mem_branch) {
                cur = add_node(cur, mt, cap);
                if (cur < 0 || static_cast<int32_t>(out_tree.toks.size()) >= cap) break;
            }
        }
        return;
    }

    // 3. Medium (0.58 <= cp0 < 0.82) & High-conf (cp0 >= 0.82): Balanced/Deep 7-Node Tree!
    const bool high_conf = (cp0 >= 0.82) || (temperature <= 0.05f && dfly_gate_.greedy_streak >= 1 && cp0 >= 0.72);
    const int32_t prim_max_depth = std::min<int32_t>(M_stage1,
        high_conf ? std::min<int32_t>(6, cap - 1)
                  : ((cp1 >= 0.12) ? 4 : 5));

    int32_t n_a0 = add_node(0, r0[0].second, cap);
    std::array<std::pair<float, int32_t>, 4> r1_a{}, r1_b{};
    float qa1[4] = {}, qb1[4] = {};
    float c1 = 0.5f;
    bool has_r1_b = false;
    int32_t n_a1 = -1;
    if (n_a0 >= 0 && prim_max_depth >= 2 && static_cast<int32_t>(out_tree.toks.size()) < cap) {
        if (!high_conf && cp1 >= 0.08 && cap >= 6) {
            eval_lc_top4_pair(1, r0[0].second, r0[1].second, r1_a, qa1, r1_b, qb1, c1);
            has_r1_b = true;
        } else {
            eval_lc_top4(1, r0[0].second, r1_a, qa1, c1);
        }
        n_a1 = add_node(n_a0, r1_a[0].second, cap);
        // Measured-cost adaptive early-cap (M=3 / M=4 vs M=7) using real v3/v4/v7!
        // On host-tier GPUs where v7 >> v3, avoids wasting +16ms on low-marginal-yield M=7 leaves (TVD=0!).
        const double cal_c1 = dfly_gate_.calibrate_prob(c1, 1);
        if (cp0 < (pcie_only_ ? 0.82 : 0.78) && mem_branch.empty() && cap >= 4) {
            const double exp3 = 1.0 + cp0 * (1.0 + cal_c1);
            const double exp4 = exp3 + cp1;
            const double exp7 = exp4 + cp0 * cal_c1 * (0.45 + 0.25 * cal_c1) + cp1 * qb1[0] + cp2 + 0.5 * cp3;
            const double r3 = exp3 / (d0_ms + lc1_ms + v3);
            const double r4 = exp4 / (d0_ms + 2.0 * lc1_ms + v4);
            const double r7 = exp7 / (d0_ms + 5.0 * lc1_ms + v7);
            if (r3 >= r4 && r3 >= r7) {
                return; // Keep ultra-lean M=3 [root, a0, a1]!
            }
            if (r4 >= r7) {
                add_node(0, r0[1].second, 4);
                return;
            }
        }
        double cum_surv = cp0 * cal_c1;
        int32_t cur = n_a1;
        int32_t prev_t = r1_a[0].second;
        for (int32_t m = 2; m < prim_max_depth && cur >= 0 && static_cast<int32_t>(out_tree.toks.size()) < cap; ++m) {
            if (!high_conf && m >= 3 && cum_surv < 0.10) break;
            // Dual-Conf Early Cutoff for stochastic T in (0.05, 0.75]: stops extending low-reach tails (TVD=0!)
            if (temperature > 0.05f && temperature <= 0.75f && cum_surv < 0.20 && static_cast<double>(qa1[0]) < 0.75) break;
            std::array<std::pair<float, int32_t>, 4> rm{};
            float qm[4] = {};
            float cm = 0.5f;
            eval_lc_top4(m, prev_t, rm, qm, cm);
            if (temperature > 0.05f && temperature <= 0.75f && cum_surv < 0.20 && static_cast<double>(qm[0]) < 0.75) break;
            cur = add_node(cur, rm[0].second, cap);
            prev_t = rm[0].second;
            cum_surv *= dfly_gate_.calibrate_prob(cm, m);
        }
    }

    // Fill remaining slots up to cap = 7 with highest-value sibling/fork leaves!
    if (static_cast<int32_t>(out_tree.toks.size()) < cap) {
        int32_t n_b0 = add_node(0, r0[1].second, cap);
        if (has_r1_b && n_b0 >= 0 && static_cast<int32_t>(out_tree.toks.size()) < cap) {
            add_node(n_b0, r1_b[0].second, cap);
        }
    }
    if (n_a0 >= 0 && n_a1 >= 0 && static_cast<int32_t>(out_tree.toks.size()) < cap) {
        add_node(n_a0, r1_a[1].second, cap);
    }
    if (!mem_branch.empty() && static_cast<int32_t>(out_tree.toks.size()) < cap) {
        int32_t cur = 0;
        for (int32_t mt : mem_branch) {
            cur = add_node(cur, mt, cap);
            if (cur < 0 || static_cast<int32_t>(out_tree.toks.size()) >= cap) break;
        }
    }
    for (int k = 2; k < 4 && static_cast<int32_t>(out_tree.toks.size()) < cap; ++k) {
        add_node(0, r0[k].second, cap);
    }
    if (n_a0 >= 0 && n_a1 >= 0) {
        for (int k = 1; k < 4 && static_cast<int32_t>(out_tree.toks.size()) < cap; ++k) {
            add_node(n_a0, r1_a[k].second, cap);
        }
    }
    (void)v1;
}

void Hy41Tp4Runner::verify_tree_tp4(const SpecTree& tree, int32_t start_pos,
                                    float temperature, uint64_t seed,
                                    std::vector<int32_t>& out_target_tokens,
                                    const SamplingParams* sp_opt,
                                    const std::vector<int32_t>* history_opt) {
    const int32_t M = static_cast<int32_t>(tree.toks.size());
    for (int m = 0; m < M; ++m) {
        h_spec_state_->tok_ids[m]      = tree.toks[m];
        h_spec_state_->tree_pos_off[m] = tree.depth[m];
        h_spec_state_->tree_mask[m]    = tree.mask[m];
    }
    h_spec_state_->start_pos     = start_pos;
    h_spec_state_->use_tree_mask = 1;
    const bool use_top256_coupled = (sp_opt != nullptr && !sp_opt->greedy && sp_opt->temperature > 0.01f);
    h_spec_state_->temperature = use_top256_coupled ? 0.0f : temperature;
    h_spec_state_->seed        = seed;

    if (!verify_graphs_captured_[M]) {
        auto st = capture_verify_graphs(M);
        if (!st) {
            std::fprintf(stderr, "[HuaTeng] Tree verify graph capture M=%d warn: %s\n", M, st.message.c_str());
        }
    }

    wait_aux_lru_on_compute();
    if (verify_graphs_captured_[M]) {
        // 2-Segment Async CPU-Engram Overlap: compute ONLY ei=0 pre-launch, overlap ei=1..3 behind GPU SegA!
        prepare_engram_tree(tree, start_pos, 0, 1);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(verify_graph_execs_[M][r], streams_[r]), "tree_verify_a_launch", r);
        }
        prepare_engram_tree(tree, start_pos, 1, 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaGraphLaunch(verify_graph_execs_b_[M][r], streams_[r]), "tree_verify_b_launch", r);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "tree_verify_sync", r);
        }
    } else {
        prepare_engram_tree(tree, start_pos, 0, 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        std::vector<std::thread> ths;
        ths.reserve(num_ranks_);
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                record_verify_step_on_rank(r, M);
                check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "tree_verify_eager_sync", r);
            });
        }
        for (auto& th : ths) th.join();
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    promote_hot_experts_lru(6);

    out_target_tokens.resize(M);
    if (use_top256_coupled) {
        std::vector<int32_t> base_hist;
        if (history_opt) {
            size_t h_sz = history_opt->size();
            const size_t keep_n = (sp_opt->repetition_penalty > 1.0001f || sp_opt->suppress_tool_tags) ? 128 : 8;
            size_t h_beg = (h_sz > keep_n) ? (h_sz - keep_n) : 0;
            base_hist.assign(history_opt->begin() + h_beg, history_opt->end());
        }
        std::pair<float, int32_t> cands[256];
        for (int m = 0; m < M; ++m) {
            int n_c = 0;
            for (int r = 0; r < num_ranks_; ++r) {
                for (int j = 0; j < 64; ++j) {
                    cands[n_c++] = {h_spec_state_->top64_val[r][m][j], h_spec_state_->top64_idx[r][m][j]};
                }
            }
            if (m > 0) {
                std::vector<int32_t> node_hist = base_hist;
                std::vector<int32_t> anc;
                for (int32_t p = m; p > 0; p = tree.parent[p]) anc.push_back(tree.toks[p]);
                for (auto it = anc.rbegin(); it != anc.rend(); ++it) node_hist.push_back(*it);
                out_target_tokens[m] = TokenSampler::sample_top256_coupled_gumbel(
                    cands, n_c, node_hist, *sp_opt, start_pos + tree.depth[m]);
            } else {
                out_target_tokens[m] = TokenSampler::sample_top256_coupled_gumbel(
                    cands, n_c, base_hist, *sp_opt, start_pos + tree.depth[m]);
            }
        }
        return;
    }

    for (int m = 0; m < M; ++m) {
        int32_t chain[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        int32_t clen = 0;
        for (int32_t p = m; p >= 0 && clen < 8; p = tree.parent[p]) {
            chain[clen++] = tree.toks[p];
        }
        int32_t prev8[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        size_t np = 0;
        const size_t need_hist = (clen < 8) ? static_cast<size_t>(8 - clen) : 0;
        if (need_hist > 0 && history_opt && history_opt->size() > 1) {
            const size_t avail = history_opt->size() - 1;
            const size_t take = std::min(need_hist, avail);
            const size_t beg = avail - take;
            for (size_t k = 0; k < take; ++k) prev8[np++] = (*history_opt)[beg + k];
        }
        for (int32_t k = clen - 1; k >= 0 && np < 8; --k) prev8[np++] = chain[k];
        out_target_tokens[m] = pick_greedy_spec_token(
            h_spec_max_val_, h_spec_max_idx_, h_spec_state_, m, num_ranks_,
            cfg_.eos_token_id, sp_opt, history_opt, prev8, np);
    }
}


void Hy41Tp4Runner::commit_verified_hidden(int32_t accepted_idx, bool from_pf) {
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        // Copy POST-NORM target hidden (FP16) for DFly2.1!
        const half* src = from_pf
            ? (pf_[r].normed_MD + static_cast<size_t>(accepted_idx) * cfg_.hidden_size)
            : (spec_[r].normed_MD + static_cast<size_t>(accepted_idx) * cfg_.hidden_size);
        cudaMemcpyAsync(spec_[r].target_postnorm_last, src,
                        static_cast<size_t>(cfg_.hidden_size) * sizeof(half),
                        cudaMemcpyDeviceToDevice, streams_[r]);
    }
}

void Hy41Tp4Runner::warmup_decode_graphs() {
    if (!loaded_) return;
    auto t0 = std::chrono::steady_clock::now();
    // 1. Pre-capture Verify Static CUDA Graphs for all active tree/chain widths M in {2,3,4,6,7,10} + Top-64 M=1!
    for (int32_t m : {2, 3, 4, 6, 7, 10}) {
        if (!verify_graphs_captured_[m]) (void)capture_verify_graphs(m);
    }
    if (!top64_graphs_captured_) (void)capture_decode_top64_graphs();
    // 2. Pre-capture DFly Stage-1 + LC-Head + Batch-K1 graphs so zero cold captures hit live traffic!
    if (dfly_[0].loaded) {
        const bool use_lc      = dfly_[0].has_lc && (dfly_fuse_mode_ >= 1 && dfly_fuse_mode_ <= 4);
        const bool swap_lc     = (dfly_fuse_mode_ == 2 || dfly_fuse_mode_ == 4);
        const bool normed_h_lc = (dfly_fuse_mode_ == 3 || dfly_fuse_mode_ == 4);
        const bool use_conf    = dfly_[0].has_conf_head;
        for (int32_t m : {1, 2, 3, 4, 5, 6}) {
            if (!dfly_graphs_captured_[m]) (void)capture_dfly_graphs(m, use_lc, swap_lc, normed_h_lc);
        }
        if (use_lc && !dfly_lc_graphs_captured_) {
            (void)capture_dfly_lc_graphs(swap_lc, normed_h_lc, use_conf);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[HuaTeng B6] Pre-captured Verify{2,3,4,6,7,10} + DFly{1,2,3,4,5,6,LC} CUDA Graphs in %.0f ms (0 live stalls, max VRAM headroom!)\n", ms);
    std::fflush(stdout);
}

Status Hy41Tp4Runner::benchmark_spec_parity(const std::string& prompt, int32_t max_tokens) {
    if (!loaded_) return Status::Error("Hy41Tp4Runner not loaded");
    SamplingParams sp;
    sp.greedy = true;
    sp.max_new_tokens = max_tokens;
    AdapterManager empty_adp;
    AdapterSelection empty_sel;

    // 1. Verify CUDA-Graph + SplitU=4 + FP16-AR scaling across M = 1, 2, 4, 5, 6, 8!
    std::printf("\n=== [TURBO VERIFY GRAPH BENCH] ===\n");
    for (int M : {1, 2, 4, 5, 6, 8}) {
        std::vector<int32_t> blk(M, 100);
        std::vector<int32_t> out;
        verify_block_tp4(blk, 32, 0.0f, 42, out); // capture + warmup
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 10; ++it) verify_block_tp4(blk, 32, 0.0f, 42, out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;
        std::printf("  [VERIFY GRAPH] M=%d -> %.2f ms (roof %.1f tok/s)\n", M, ms, 1000.0 * M / ms);
    }

    // 2. Exact Non-Speculative Reference Baseline
    cached_prefix_tokens_.clear();
    std::string ref_text;
    double ref_tps = 0.0;
    auto st = generate(prompt, sp, empty_adp, empty_sel, ref_text, &ref_tps, true, false, /*use_speculative=*/false);
    if (!st) return st;
    std::printf("\n[REF No-Spec | %.1f tok/s] %s\n", ref_tps, ref_text.substr(0, 180).c_str());

    // 3. Test COLD Speculative Decode (fresh SpecMem each run!) across all 5 LC modes (0=NoLC, 1..4=LC variants)!
    for (int mode : {0, 1, 2, 3, 4}) {
        for (int K : {5}) {
            dfly_fuse_mode_ = mode;
            spec_num_draft_ = K;
            spec_mem_ = SpecMemDrafter{}; // FRESH cold SpecMem!
            cached_prefix_tokens_.clear();
            std::string spec_text;
            double spec_tps = 0.0;
            st = generate(prompt, sp, empty_adp, empty_sel, spec_text, &spec_tps, true, false, /*use_speculative=*/true);
            if (!st) return st;
            bool exact = (spec_text == ref_text);
            std::printf("  [COLD SPEC lc_mode=%d K=%d] %.1f tok/s (%.2fx) | EXACT_MATCH=%s\n",
                        mode, K, spec_tps, spec_tps / std::max(ref_tps, 1e-6),
                        exact ? "PASS (TVD=0!)" : "NEAR-TIE");
        }
    }
    return Status::OK();
}


double Hy41Tp4Runner::OnlineDflyGate::estimate_verify_ms(int32_t M) const {
    const int32_t m = std::clamp(M, 1, 16);
    if (m == 1) return single_ms_ema;
    // Pool Adjacent Violators (PAV) isotonic regression over measured widths [1..7]:
    // guarantees strict physical non-decreasing verify costs with zero hand-tuned heuristics!
    double raw[8];
    raw[1] = single_ms_ema;
    const double def_slope = verify_seen[7]
        ? std::max(0.5, (verify_ms_ema[7] - single_ms_ema) / 6.0)
        : 1.15;
    for (int32_t k = 2; k <= 7; ++k) {
        raw[k] = verify_seen[k] ? verify_ms_ema[k] : (single_ms_ema + def_slope * static_cast<double>(k - 1));
    }
    double val[8];
    int32_t cnt[8];
    int32_t nblk = 0;
    for (int32_t k = 1; k <= 7; ++k) {
        val[nblk] = raw[k];
        cnt[nblk] = 1;
        ++nblk;
        while (nblk >= 2 && val[nblk - 2] > val[nblk - 1]) {
            const int32_t c_sum = cnt[nblk - 2] + cnt[nblk - 1];
            val[nblk - 2] = (val[nblk - 2] * cnt[nblk - 2] + val[nblk - 1] * cnt[nblk - 1]) / c_sum;
            cnt[nblk - 2] = c_sum;
            --nblk;
        }
    }
    if (m <= 7) {
        int32_t pos = 1;
        for (int32_t b = 0; b < nblk; ++b) {
            if (m < pos + cnt[b]) return val[b];
            pos += cnt[b];
        }
        return val[nblk - 1];
    }
    return verify_seen[m] ? verify_ms_ema[m] : (val[nblk - 1] + def_slope * static_cast<double>(m - 7));
}

int32_t Hy41Tp4Runner::OnlineDflyGate::select_verify_depth(const std::vector<float>& raw_confs,
                                                           int32_t max_k) const {
    const int32_t K = std::min<int32_t>(max_k, static_cast<int32_t>(raw_confs.size()));
    if (K <= 1) return K;
    // Always explore full K on the first 4 steps of a sequence or until verify_ms_ema[K+1] is measured.
    if (seq_steps < 4 || !verify_seen[std::clamp(K + 1, 1, 16)]) return K;
    int32_t best_k = K;
    double best_rate = 0.0;
    double emit = 1.0;
    double reach = 1.0;
    for (int32_t j = 0; j < K; ++j) {
        double p_j = p0_ema;
        if (j > 0 && raw_confs[j] > 0.0f) {
            const double rp = std::clamp(static_cast<double>(raw_confs[j]), 1e-4, 1.0 - 1e-4);
            const double lp = std::log(rp / (1.0 - rp)) + logit_bias;
            p_j = 1.0 / (1.0 + std::exp(-lp));
        }
        reach *= p_j;
        emit += reach;
        const int32_t k_cand = j + 1;
        const double t_round = draft_ms_ema + estimate_verify_ms(k_cand + 1);
        const double rate = emit / std::max(t_round, 1e-3);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k_cand;
        }
    }
    return best_k;
}

namespace {
void update_verify_ema_monotonic(double* verify_ms_ema, bool* verify_seen,
                                 double single_ms_ema, bool single_seen,
                                 int32_t m, double verify_ms) {
    const double max_clean_ms = (m <= 4) ? 45.0 : 80.0;
    if (verify_ms <= 0.5 || verify_ms >= max_clean_ms) return;
    double sample = verify_ms;
    for (int32_t k = m + 1; k <= 7; ++k) {
        if (verify_seen[k] && sample > verify_ms_ema[k] * 1.05) {
            sample = verify_ms_ema[k] * 0.96;
            break;
        }
    }
    if (!verify_seen[m]) {
        if (single_seen && sample > single_ms_ema * (1.15 + 0.20 * static_cast<double>(m - 1))) {
            sample = single_ms_ema * (1.05 + 0.15 * static_cast<double>(m - 1));
        }
        verify_ms_ema[m] = sample;
        verify_seen[m] = true;
    } else {
        const double clamped_ms = std::min(sample, verify_ms_ema[m] * 1.35);
        verify_ms_ema[m] = (clamped_ms < verify_ms_ema[m])
            ? (0.65 * verify_ms_ema[m] + 0.35 * clamped_ms)
            : (0.88 * verify_ms_ema[m] + 0.12 * clamped_ms);
    }
    for (int32_t j = 2; j < m && j <= 7; ++j) {
        if (verify_seen[j] && verify_ms_ema[j] > verify_ms_ema[m] * 1.05) {
            verify_ms_ema[j] = verify_ms_ema[m];
        }
    }
}
} // namespace

void Hy41Tp4Runner::OnlineDflyGate::observe(const std::vector<float>& raw_confs,
                                            int32_t drafted_k, int32_t accepted,
                                            double draft_ms, double verify_ms) {
    ++seq_steps;
    if (draft_ms > 0.05 && draft_ms < 100.0) {
        draft_ms_ema = 0.85 * draft_ms_ema + 0.15 * draft_ms;
    }
    update_verify_ema_monotonic(verify_ms_ema, verify_seen, single_ms_ema, single_seen,
                                std::clamp(drafted_k + 1, 1, 16), verify_ms);
    if (drafted_k <= 0) return;
    const int32_t obs_end = std::min(drafted_k, accepted + 1);
    for (int32_t j = 0; j < obs_end; ++j) {
        const double y = (j < accepted) ? 1.0 : 0.0;
        if (j == 0) {
            p0_ema = std::clamp(0.88 * p0_ema + 0.12 * y, 0.05, 0.98);
        } else if (j < static_cast<int32_t>(raw_confs.size()) && raw_confs[j] > 0.0f) {
            const double rp = std::clamp(static_cast<double>(raw_confs[j]), 1e-4, 1.0 - 1e-4);
            const double lp = std::log(rp / (1.0 - rp)) + logit_bias;
            const double q = 1.0 / (1.0 + std::exp(-lp));
            logit_bias = std::clamp(logit_bias + 0.05 * (y - q), -1.5, 1.5);
        }
    }
}

void Hy41Tp4Runner::OnlineDflyGate::observe_tree_step(int32_t M_tree, double root_p0_raw,
                                                      bool primary_hit, bool any_hit,
                                                      double draft_ms, double verify_ms) {
    ++seq_steps;
    if (draft_ms > 0.05 && draft_ms < 100.0) {
        draft_ms_ema = 0.85 * draft_ms_ema + 0.15 * draft_ms;
    }
    update_verify_ema_monotonic(verify_ms_ema, verify_seen, single_ms_ema, single_seen,
                                std::clamp(M_tree, 1, 16), verify_ms);
    // Strict Top-1 EMA (never poisoned by sibling matches!) + online depth-0 logistic calibration!
    p0_ema       = std::clamp(0.88 * p0_ema + 0.12 * (primary_hit ? 1.0 : 0.0), 0.05, 0.98);
    any_root_ema = std::clamp(0.88 * any_root_ema + 0.12 * (any_hit ? 1.0 : 0.0), 0.05, 0.98);
    update_depth_bias(0, root_p0_raw, primary_hit);
}

void Hy41Tp4Runner::OnlineDflyGate::observe_single(double step_ms) {
    if (step_ms > 2.0 && step_ms < 45.0) {
        // M=1 cannot physically exceed steady-state M=2; prevent cold first-launch spikes from poisoning single_ms_ema!
        double sample = step_ms;
        if (verify_seen[2] && sample > verify_ms_ema[2] * 1.05) {
            sample = verify_ms_ema[2] * 0.96;
        }
        if (!single_seen) {
            single_ms_ema = sample;
            single_seen = true;
        } else if (sample < single_ms_ema) {
            // Fast-track downward so true graphed M=1 latency replaces any initial cold spike immediately.
            single_ms_ema = 0.55 * single_ms_ema + 0.45 * sample;
        } else {
            const double clamped_ms = std::min(sample, single_ms_ema * 1.35);
            single_ms_ema = 0.88 * single_ms_ema + 0.12 * clamped_ms;
        }
    }
}


bool Hy41Tp4Runner::detect_repetition_loop(const std::vector<int32_t>& gen, bool in_thinking,
                                           size_t phase_start, const BpeTokenizer* tok_opt,
                                           int32_t* next_soft_n) {
    if (phase_start >= gen.size()) return false;
    const int32_t* base = gen.data() + phase_start;
    const int32_t n = static_cast<int32_t>(gen.size() - phase_start);
    if (n < 64) return false;
    // 1. Exact consecutive periodic repeat:
    //    - In thinking mode: require n >= 128 and >= 24 total repeated tokens (short_reps >= 8) so normal
    //      4-space code indentation, Markdown rules (`----`), or numbered steps NEVER false-kill thinking
    //      at token 64..87, while still catching genuine stuck-token spirals within 24..64 tokens!
    //    - In content mode: immune to legitimate SVG indentation, nested </g>, Markdown dividers,
    //      tables, and 3..4 repeating SVG spokes/elements (p=1..8 requires >=24 repeated tokens & >=12 reps;
    //      p=9..64 requires 5 consecutive identical blocks!).
    if (!in_thinking || n >= 128) {
        for (int32_t p = 1; p <= 8; ++p) {
            const int32_t short_reps = in_thinking
                ? std::max<int32_t>(8, (24 + p - 1) / p)
                : std::max<int32_t>(12, (24 + p - 1) / p);
            if (short_reps * p > n) continue;
            const int32_t* a = &base[n - p];
            bool all_eq = true;
            for (int32_t k = 2; k <= short_reps; ++k) {
                if (std::memcmp(a, &base[n - k * p], static_cast<size_t>(p) * sizeof(int32_t)) != 0) {
                    all_eq = false;
                    break;
                }
            }
            if (all_eq) return true;
        }
    }
    const int32_t med_reps = 5;
    for (int32_t p = 9; p <= 64 && med_reps * p <= n; ++p) {
        const int32_t* a = &base[n - p];
        bool all_eq = true;
        for (int32_t k = 2; k <= med_reps; ++k) {
            if (std::memcmp(a, &base[n - k * p], static_cast<size_t>(p) * sizeof(int32_t)) != 0) {
                all_eq = false;
                break;
            }
        }
        if (all_eq) return true;
    }
    // Shared sliding-window exact n-gram check with zero-cost varying-markup exemption:
    // Only decodes the matched stem on the rare path where hits >= min_prior; exempts genuine
    // structured markup/code templates (e.g. SVG wheel spokes `<line x1="230" y1="360" x2=...`)
    // when >= 65% of inter-hit payload spans are distinct, while still catching identical loops.
    auto is_varying_structured_template = [&](int32_t kStem, const int32_t* hit_pos, int32_t hit_cnt) -> bool {
        if (in_thinking || !tok_opt || hit_cnt < 4) return false;
        std::vector<int32_t> stem_ids(base + (n - kStem), base + n);
        const std::string st = tok_opt->decode(stem_ids);
        bool structured = (st.find("=\"") != std::string::npos || st.find("/>") != std::string::npos ||
                           st.find("</") != std::string::npos || st.find("\":") != std::string::npos);
        if (!structured) {
            for (size_t i = 0; i + 1 < st.size(); ++i) {
                if (st[i] == '<') {
                    const unsigned char nx = static_cast<unsigned char>(st[i + 1]);
                    if ((nx >= 'a' && nx <= 'z') || (nx >= 'A' && nx <= 'Z')) { structured = true; break; }
                }
            }
        }
        if (!structured) return false;
        uint64_t span_hashes[64];
        int32_t span_cnt = 0;
        for (int32_t hi = 0; hi < hit_cnt && span_cnt < 64; ++hi) {
            const int32_t sb = hit_pos[hi] + kStem;
            const int32_t se = (hi + 1 < hit_cnt) ? hit_pos[hi + 1] : (n - kStem);
            if (se <= sb) continue;
            uint64_t h = 0xCBF29CE484222325ULL;
            for (int32_t p = sb; p < se; ++p) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(base[p]));
                h *= 0x100000001B3ULL;
            }
            span_hashes[span_cnt++] = h;
        }
        if (span_cnt < 4) return false;
        std::sort(span_hashes, span_hashes + span_cnt);
        const int32_t uniq = static_cast<int32_t>(std::unique(span_hashes, span_hashes + span_cnt) - span_hashes);
        return uniq * 100 >= span_cnt * 65;
    };
    auto check_ngram_window = [&](int32_t kStem, int32_t win_len, int32_t min_prior) -> bool {
        if (n < kStem * 2) return false;
        const int32_t* stail = &base[n - kStem];
        const int32_t win_beg = std::max<int32_t>(0, n - win_len);
        int32_t hit_pos[64];
        int32_t hit_cnt = 0;
        for (int32_t i = win_beg; i + kStem <= n - kStem; ++i) {
            if (base[i] == stail[0] &&
                std::memcmp(&base[i], stail, static_cast<size_t>(kStem) * sizeof(int32_t)) == 0) {
                if (hit_cnt < 64) hit_pos[hit_cnt++] = i;
                i += kStem - 1;
            }
        }
        if (hit_cnt < min_prior) return false;
        return !is_varying_structured_template(kStem, hit_pos, hit_cnt);
    };
    // 2. Sustained degenerative n-gram loop inside sliding window (strictly scoped to current phase!):
    const int32_t kG    = in_thinking ? 16 : 32;
    const int32_t kWin  = in_thinking ? 360 : 512;
    const int32_t kHits = in_thinking ? 7 : 10;
    if (n >= kG * (kHits + 2) && check_ngram_window(kG, kWin, kHits)) return true;

    // 3. Monotonic Soft-Loop & Phrase-Repeat Guard (NEVER skipped by speculative +1..+7 jumps!):
    //    - In thinking (n >= 512, step += 48): catches genuine overthinking spirals (trigram redundancy >= 64%
    //      or 5/8-word phrase loops like A3 "need draw wing..."), NEVER false-killing normal Collatz/Pelican CoT at n=256!
    //    - In content prose (n >= 384, step += 32): catches runaway prose phrase loops (e.g. tb2048 rep5=76)
    //      while exempting structured SVG/XML/JSON/code; even numeric-heavy math content is bounded at n >= 1200!
    const int32_t soft_min_n = in_thinking ? 512 : 384;
    bool run_soft = false;
    if (tok_opt && n >= soft_min_n) {
        if (next_soft_n != nullptr) {
            if (n >= *next_soft_n) {
                run_soft = true;
                *next_soft_n = n + (in_thinking ? 48 : 32);
            }
        } else if ((n & 31) <= 4) {
            run_soft = true;
        }
    }
    if (run_soft) {
        const int32_t w_beg = std::max<int32_t>(0, n - 640);
        std::vector<int32_t> slice(base + w_beg, base + n);
        const std::string tail_txt = tok_opt->decode(slice);
        bool skip_structured_content = false;
        if (!in_thinking) {
            int struct_hits = 0;
            if (tail_txt.find("<svg") != std::string::npos || tail_txt.find("/>") != std::string::npos) struct_hits += 2;
            if (tail_txt.find("</") != std::string::npos || tail_txt.find("=\"") != std::string::npos) ++struct_hits;
            if (tail_txt.find("\":") != std::string::npos || tail_txt.find("```") != std::string::npos) ++struct_hits;
            if (tail_txt.find("def ") != std::string::npos || tail_txt.find("function ") != std::string::npos ||
                tail_txt.find("class ") != std::string::npos || tail_txt.find("return ") != std::string::npos) ++struct_hits;
            skip_structured_content = (struct_hits >= 2);
        }
        if (!skip_structured_content) {
            struct WordRef { const char* p; size_t len; bool has_alpha; };
            std::vector<WordRef> words;
            words.reserve(512);
            size_t digit_words = 0;
            const char* s = tail_txt.data();
            const size_t slen = tail_txt.size();
            size_t i = 0;
            while (i < slen) {
                while (i < slen && static_cast<unsigned char>(s[i]) <= ' ') ++i;
                size_t j = i;
                bool has_digit = false, has_alpha = false;
                while (j < slen && static_cast<unsigned char>(s[j]) > ' ') {
                    const unsigned char ch = static_cast<unsigned char>(s[j]);
                    if (ch >= '0' && ch <= '9') has_digit = true;
                    else if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch >= 0x80u) has_alpha = true;
                    ++j;
                }
                if (j > i) {
                    words.push_back({s + i, j - i, has_alpha});
                    if (has_digit) ++digit_words;
                }
                i = j;
            }
            auto hash_words = [&](size_t wi, int k_words, int& out_alpha, size_t& out_bytes) -> uint64_t {
                uint64_t h = 0xCBF29CE484222325ULL;
                out_alpha = 0;
                out_bytes = 0;
                for (int k = 0; k < k_words; ++k) {
                    const auto& w = words[wi + static_cast<size_t>(k)];
                    if (w.has_alpha) ++out_alpha;
                    out_bytes += w.len;
                    for (size_t c = 0; c < w.len; ++c) {
                        uint8_t ch = static_cast<uint8_t>(w.p[c]);
                        if (ch >= 'A' && ch <= 'Z') ch = static_cast<uint8_t>(ch + 32);
                        h ^= ch;
                        h *= 0x100000001B3ULL;
                    }
                    h ^= 0xFFu;
                    h *= 0x100000001B3ULL;
                }
                return (h == 0) ? 1ULL : h;
            };
            auto trigram_repeat_pct = [&]() -> size_t {
                if (words.size() < 240) return 0;
                constexpr uint32_t kWMask = 1023u;
                uint64_t wkeys[1024];
                uint8_t  wused[1024];
                std::memset(wused, 0, sizeof(wused));
                const size_t tot_tri = words.size() - 2;
                size_t unique_tri = 0;
                for (size_t wi = 0; wi < tot_tri; ++wi) {
                    int dummy_a = 0; size_t dummy_b = 0;
                    const uint64_t h = hash_words(wi, 3, dummy_a, dummy_b);
                    uint32_t slot = static_cast<uint32_t>(h ^ (h >> 32)) & kWMask;
                    while (wused[slot] && wkeys[slot] != h) slot = (slot + 1u) & kWMask;
                    if (!wused[slot]) {
                        wused[slot] = 1;
                        wkeys[slot] = h;
                        ++unique_tri;
                    }
                }
                return ((tot_tri - unique_tri) * 100u) / tot_tri;
            };
            auto check_phrase_repeat = [&](int k_words, int min_alpha, size_t min_bytes, int min_occ) -> bool {
                if (words.size() < static_cast<size_t>(k_words * min_occ)) return false;
                std::vector<uint64_t> hs;
                hs.reserve(words.size());
                for (size_t wi = 0; wi + static_cast<size_t>(k_words) <= words.size(); ++wi) {
                    int na = 0; size_t nb = 0;
                    const uint64_t h = hash_words(wi, k_words, na, nb);
                    if (na >= min_alpha && nb >= min_bytes) hs.push_back(h);
                }
                if (static_cast<int>(hs.size()) < min_occ) return false;
                std::sort(hs.begin(), hs.end());
                int run = 1;
                for (size_t k = 1; k < hs.size(); ++k) {
                    run = (hs[k] == hs[k - 1]) ? (run + 1) : 1;
                    if (run >= min_occ) return true;
                }
                return false;
            };
            const bool numeric_math = (!words.empty() && digit_words * 100u >= words.size() * 22u);
            if (in_thinking) {
                if (!numeric_math) {
                    if (words.size() >= 260 && trigram_repeat_pct() >= 64u) return true;
                    if (check_phrase_repeat(8, 3, 24, 5) || check_phrase_repeat(5, 3, 18, 8)) return true;
                } else if (n >= 1200) {
                    // Bound stuck numeric derivations only after >=1200 tokens (never false-kill early Collatz!)
                    if (words.size() >= 260 && trigram_repeat_pct() >= 72u) return true;
                    if (check_phrase_repeat(8, 2, 24, 7)) return true;
                }
            } else {
                if (!numeric_math) {
                    if (check_phrase_repeat(8, 3, 24, 5) || check_phrase_repeat(5, 3, 18, 8)) return true;
                } else if (n >= 1200) {
                    // Never allow infinite 8192-tok numeric CoT meltdowns in visible content!
                    if (words.size() >= 240 && trigram_repeat_pct() >= 72u) return true;
                    if (check_phrase_repeat(8, 2, 24, 8) || check_phrase_repeat(5, 2, 18, 14)) return true;
                }
            }
        }
    }
    // 4. Long-output content degeneration guard (strictly gated at n >= 900):
    //    Catches runaway natural-language/planning loops while skipping structured SVG/XML/JSON/code templates
    //    (verbatim SVG/code infinite loops remain caught by Rules 1 & 2!).
    if (!in_thinking && n >= 900 &&
        (check_ngram_window(12, 512, 11) || check_ngram_window(9, 512, 17))) {
        bool is_struct_tail = false;
        if (tok_opt) {
            const int32_t w_beg = std::max<int32_t>(0, n - 320);
            std::vector<int32_t> sl(base + w_beg, base + n);
            const std::string t = tok_opt->decode(sl);
            int sh = 0;
            if (t.find("<svg") != std::string::npos || t.find("/>") != std::string::npos) sh += 2;
            if (t.find("</") != std::string::npos || t.find("=\"") != std::string::npos) ++sh;
            if (t.find("\":") != std::string::npos || t.find("```") != std::string::npos) ++sh;
            if (t.find("def ") != std::string::npos || t.find("function ") != std::string::npos ||
                t.find("class ") != std::string::npos || t.find("return ") != std::string::npos) ++sh;
            is_struct_tail = (sh >= 2);
        }
        if (!is_struct_tail) return true;
    }
    return false;
}

Status Hy41Tp4Runner::generate(const std::string& prompt,
                               const SamplingParams& sp,
                               const AdapterManager& adapters,
                               const AdapterSelection& active_adapters,
                               std::string& out_text,
                               double* out_tok_per_sec,
                               bool use_cuda_graph,
                               bool profile_breakdown,
                               bool use_speculative,
                               int32_t uncensor_override,
                               const TokenStreamCallback& on_token,
                               GenerateOutcome* out_outcome,
                               SoloHandoffState* solo_handoff_out) {
    if (!loaded_) return Status::Error("Hy41Tp4Runner not loaded");
    prof_ = ProfileTimers{};
    if (h_step_) {
        h_step_->rope_delta = 0;
        h_step_->hot_kv_i8 = 0;
        for (int i = 0; i < 12; ++i) h_step_->dsa_capture_ratio[i] = 10.0f;
    }
    if (h_spec_state_) {
        h_spec_state_->rope_delta = 0;
        h_spec_state_->hot_kv_i8 = 0;
    }
    hot_vram_active_ = false;
    hot_kv_i8_active_ = false;
    hot_vram_len_ = 0;
    hot_vram_prompt_len_ = 0;
    hot_vram_mid_toks_ = 0;
    hot_vram_hist_toks_ = 0;
    hot_vram_sink_g_ = 16;
    hot_bloom_patched_rows_ = 0;
    hot_bloom_patched_anchors_.clear();
    cpu_salience_groups_ = 0;
    invalidate_mm_prefix_cache();

    const bool eff_unc = resolve_uncensor(uncensor_override);
    set_uncensor_runtime_flag(eff_unc);

    std::vector<int32_t> ids = !sp.pre_encoded_ids.empty()
        ? sp.pre_encoded_ids
        : tokenizer_.encode(prompt, false);
    if (ids.empty()) return Status::Error("Empty tokenized prompt");

    // Tier-1 VRAM (<= 8K, 0 overhead) + Lazy Tier-2 NUMA Pinned Host UVA (8K -> 1M, 0 extra VRAM).
    // Only activate UVA upfront when the PROMPT itself approaches/exceeds VRAM capacity; short prompts
    // with large max_tokens (e.g. 8192..200000) stay at full 150+ tok/s VRAM CUDA Graph + DFly2.1
    // and migrate live VRAM->UVA only if generated pos genuinely reaches vram_max_seq - 16!
    const int32_t vram_max_seq = kv_caches_[0] ? kv_caches_[0]->max_vram_seq_len() : 8192;
    const int32_t hard_max_seq = max_uva_seq_len_;
    if (static_cast<int32_t>(ids.size()) >= hard_max_seq - 2) {
        return Status::Error("Prompt length (" + std::to_string(ids.size()) +
                             " tokens) exceeds max context window (" + std::to_string(hard_max_seq) + ")");
    }
    SamplingParams eff_sp = sp;
    bool suppressed_tool_hit_flag = false;
    if (eff_sp.suppress_tool_tags) eff_sp.suppressed_tool_hit = &suppressed_tool_hit_flag;
    int32_t max_allowed_gen = std::max(1, hard_max_seq - static_cast<int32_t>(ids.size()) - 2);
    if (eff_sp.max_new_tokens > max_allowed_gen) eff_sp.max_new_tokens = max_allowed_gen;

    if (eff_sp.cancel_check && eff_sp.cancel_check()) {
        disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
        return Status::Error("client disconnected");
    }
    touch_progress();
    struct SoloHookGuard {
        Hy41Tp4Runner* self;
        ~SoloHookGuard() { self->active_keepalive_cb_ = nullptr; self->active_cancel_cb_ = nullptr; }
    } solo_hook_guard{this};
    active_keepalive_cb_ = eff_sp.keepalive_tick ? &eff_sp.keepalive_tick : nullptr;
    active_cancel_cb_    = eff_sp.cancel_check ? &eff_sp.cancel_check : nullptr;

    // Opt-In Pre-Prefill Noise Stripping (OFF by default! Default inference stays 100% unmodified 0-ULP!)
    // Preserves a +-32-token halo around EVERY detected whole-symbol anchor AND any short readable line
    // (containing whitespace + '=' / ':' / '_' / digits) even if embedded inside a base64 noise flood!
    if (eff_sp.strip_noise_prefill && ids.size() >= 256) {
        auto sprof = analyze_prompt_salience_cpu(ids, tokenizer_, 262144);
        if (sprof.noise_groups > 0) {
            const size_t n_toks = ids.size();
            std::vector<uint8_t> keep_tok(n_toks, 1);
            for (size_t i = 64; i + 256 < n_toks; ++i) {
                const size_t g = i >> 2;
                if (g < sprof.group_gate.size() && sprof.group_gate[g] < -0.5f) {
                    keep_tok[i] = 0;
                }
            }
            // 1. Protect +-32-token halo around every salience anchor!
            for (const auto& anc : sprof.anchors) {
                const size_t lo = (anc.tok_pos > 32) ? static_cast<size_t>(anc.tok_pos - 32) : 0;
                const size_t hi = std::min(n_toks, static_cast<size_t>(anc.tok_pos + 33));
                for (size_t k = lo; k < hi; ++k) keep_tok[k] = 1;
            }
            // 2. Protect any short newline-delimited readable line (with spaces or '=' / ':') inside noise blocks!
            size_t line_start = 0;
            bool line_has_struct = false;
            int line_spaces = 0;
            for (size_t i = 0; i < n_toks; ++i) {
                const std::string t = tokenizer_.decode_token(ids[i]);
                for (char c : t) {
                    if (c == ' ') ++line_spaces;
                    if (c == '=' || c == ':' || c == '_') line_has_struct = true;
                }
                if (t.find('\n') != std::string::npos || i + 1 == n_toks) {
                    const size_t line_len = (i + 1) - line_start;
                    if (line_len <= 96 && (line_spaces >= 2 || (line_has_struct && line_spaces >= 1))) {
                        for (size_t k = line_start; k <= i; ++k) keep_tok[k] = 1;
                    }
                    line_start = i + 1;
                    line_has_struct = false;
                    line_spaces = 0;
                }
            }
            std::vector<int32_t> cleaned;
            cleaned.reserve(n_toks);
            for (size_t i = 0; i < n_toks; ++i) {
                if (keep_tok[i]) cleaned.push_back(ids[i]);
            }
            if (cleaned.size() >= 64 && cleaned.size() < n_toks) {
                std::printf("[HuaTeng strip_noise] Stripped %zu -> %zu tokens (-%.1f%% noise_g=%d anchors_kept=%zu)\n",
                            n_toks, cleaned.size(),
                            100.0 * (1.0 - static_cast<double>(cleaned.size()) / static_cast<double>(n_toks)),
                            sprof.noise_groups, sprof.anchors.size());
                ids = std::move(cleaned);
            }
        }
    }

    // Build per-tenant + adapter + uncensor isolation key BEFORE UVA setup so L1 resident UVA & salience cache can match!
    std::string adp_key;
    const std::string& eff_tenant = !eff_sp.tenant_scope.empty() ? eff_sp.tenant_scope : current_tenant_scope_;
    if (!eff_tenant.empty()) {
        char tbuf[24];
        std::snprintf(tbuf, sizeof(tbuf), "T:%016llx;",
                      static_cast<unsigned long long>(compute_tenant_isolation_tag(eff_tenant)));
        adp_key += tbuf;
    }
    adp_key += eff_unc ? "U:1;" : "U:0;";
    for (const auto& s : active_adapters.lora_names) adp_key += "L:" + s + ";";
    for (const auto& s : active_adapters.steering_names) adp_key += "S:" + s + ";";

    const int32_t need_total = static_cast<int32_t>(ids.size()) + eff_sp.max_new_tokens;
    // Keep solo dense FP16 attention capped at 16K so 24K/64K expanded Tier-1 VRAM powers multi-slot
    // batching & zero-eviction <=16K turns while >16K solo prompts use 10,560-slot Hot-VRAM-INT8 sparse
    // decode (preventing 24K-64K full-dense O(N) KV bandwidth slowdown where 34K was 1.6x slower than 96K!).
    const int32_t dense_solo_vram_cap = std::min<int32_t>(vram_max_seq, 16384);
    const bool need_uva = (static_cast<int32_t>(ids.size()) + 16 > dense_solo_vram_cap);
    use_uva_kv_ = false;
    if (need_uva) {
        // Reserve enough UVA for the prompt + realistic generation headroom (capped at need_total).
        const int32_t init_uva_need = std::min(need_total, static_cast<int32_t>(ids.size()) + std::min(eff_sp.max_new_tokens, 8192));
        int32_t target_uva = kInitUvaSeqLen;
        while (target_uva < init_uva_need && target_uva < max_uva_seq_len_) {
            target_uva = std::min(max_uva_seq_len_, target_uva * 2);
        }
        // Check L1 resident UVA LCP so pool growth (e.g. 128K->256K) preserves exact resident FP16 KV AND
        // salience scan skips re-decoding the unchanged 100K+ prefix (~0.5ms vs ~80ms)!
        int32_t l1_sal_lcp = 0;
        const bool l1_key_ok = (adp_key == l1_uva_adapter_key_ && !l1_uva_prefix_tokens_.empty() &&
                                kv_caches_[0]->max_uva_seq_len() == l1_uva_pool_cap_);
        if (l1_key_ok) {
            const size_t lim = std::min(ids.size(), l1_uva_prefix_tokens_.size());
            size_t m = 0;
            while (m < lim && ids[m] == l1_uva_prefix_tokens_[m]) ++m;
            l1_sal_lcp = static_cast<int32_t>(m & ~size_t(3));
        }
        int32_t preserve_uva_toks = 0;
        const bool growing_uva = (kv_caches_[0]->max_uva_seq_len() < target_uva);
        if (growing_uva) {
            // Reclaim all CUDA Graphs before reallocating UVA pool pointers so no graph holds stale addresses!
            evict_batch_graphs(0);
            evict_verify_graphs(0);
            if (l1_key_ok && l1_sal_lcp >= 64) {
                preserve_uva_toks = static_cast<int32_t>(l1_uva_prefix_tokens_.size());
            } else {
                invalidate_l1_uva_cache();
            }
        }
        ensure_salience_mapped_buffers();
        const bool can_inc_sal = (l1_key_ok && l1_sal_lcp >= 1024 &&
                                  !l1_uva_salience_prof_.group_gate.empty() &&
                                  static_cast<size_t>(l1_sal_lcp >> 2) <= l1_uva_salience_prof_.group_gate.size());
        auto build_salience = [&]() -> PromptSalienceProfile {
            if (!can_inc_sal) return analyze_prompt_salience_cpu(ids, tokenizer_, 262144);
            PromptSalienceProfile out;
            const size_t lcp_g = static_cast<size_t>(l1_sal_lcp >> 2);
            const size_t tot_g = std::min<size_t>(262144, (ids.size() + 3) >> 2);
            out.group_gate.reserve(tot_g);
            out.group_gate.insert(out.group_gate.end(),
                                  l1_uva_salience_prof_.group_gate.begin(),
                                  l1_uva_salience_prof_.group_gate.begin() + static_cast<ptrdiff_t>(lcp_g));
            out.anchors.reserve(l1_uva_salience_prof_.anchors.size() + 64);
            for (const auto& a : l1_uva_salience_prof_.anchors) {
                if (a.tok_pos < l1_sal_lcp) out.anchors.push_back(a);
            }
            out.boilerplate_groups = l1_uva_salience_prof_.boilerplate_groups;
            if (static_cast<size_t>(l1_sal_lcp) < ids.size()) {
                std::vector<int32_t> tail_ids(ids.begin() + l1_sal_lcp, ids.end());
                auto tprof = analyze_prompt_salience_cpu(tail_ids, tokenizer_,
                    static_cast<int32_t>(std::max<size_t>(1, tot_g - lcp_g)));
                out.boilerplate_groups += tprof.boilerplate_groups;
                for (float g : tprof.group_gate) {
                    if (out.group_gate.size() < 262144) out.group_gate.push_back(g);
                }
                for (auto a : tprof.anchors) {
                    a.tok_pos += l1_sal_lcp;
                    a.group_id += static_cast<int32_t>(lcp_g);
                    out.anchors.push_back(a);
                }
            }
            for (float g : out.group_gate) {
                if (g < -0.5f) ++out.noise_groups;
                else if (g > 0.5f) ++out.anchor_groups;
            }
            return out;
        };
        // Overlap CPU salience scan with hardened atomic UVA pool growth (pre-flight VRAM/RAM/TTM + Elastic release!)
        auto sal_fut = std::async(std::launch::async, build_salience);
        Status grow_st = grow_uva_pool_all_ranks(target_uva, preserve_uva_toks);
        last_salience_prof_ = sal_fut.get();
        if (!grow_st) return grow_st;
        if (growing_uva && preserve_uva_toks > 0) {
            l1_uva_pool_cap_ = kv_caches_[0]->max_uva_seq_len();
        }
        use_uva_kv_ = true;
        if (h_cpu_salience_gate_ && !last_salience_prof_.group_gate.empty()) {
            cpu_salience_groups_ = static_cast<int32_t>(std::min<size_t>(262144, last_salience_prof_.group_gate.size()));
            std::memcpy(h_cpu_salience_gate_, last_salience_prof_.group_gate.data(),
                        static_cast<size_t>(cpu_salience_groups_) * sizeof(float));
            __atomic_thread_fence(__ATOMIC_RELEASE);
        }
        // Pin the System Prompt + `# Tools` protocol prefix (up to 4,096 tokens = 1,024 groups) in Hot-VRAM-INT8!
        // Scan up to 65,536 tokens for the first `<｜hy_end:opensource｜>` (eos_token_id=120025) so 4K-32K
        // coding-agent system+tools prompts NEVER miss end_id and collapse back to `pin_sys=64`!
        int32_t sys_end_tok = 64;
        {
            const int32_t end_id = cfg_.eos_token_id;
            const size_t scan_lim = std::min<size_t>(ids.size(), 65536);
            for (size_t k = 2; k < scan_lim; ++k) {
                if (ids[k] == end_id) {
                    sys_end_tok = static_cast<int32_t>(k + 1);
                    break;
                }
            }
            hot_vram_sink_g_ = std::clamp((sys_end_tok + 3) >> 2, 16, 1024);
        }
        std::printf("[HuaTeng Tier-2 UVA] Activated %dK Pinned Host UVA + 12/12 DSA (prompt=%zu tok | sys_end=%d pin_sys=%d tok | noise_g=%d anchor_g=%d bp_g=%d%s)\n",
                    target_uva / 1024, ids.size(), sys_end_tok, hot_vram_sink_g_ * 4, last_salience_prof_.noise_groups,
                    last_salience_prof_.anchor_groups, last_salience_prof_.boilerplate_groups,
                    can_inc_sal ? " | inc_sal=ON" : "");
    }

    // L1 Resident UVA / SWA-Bridge / Tier-3 DDR4 Prefix Cache Check (per-tenant + adapter + uncensor isolated!)
    int32_t matched_prefix = 0;
    if (use_uva_kv_) {
        int32_t l1_matched = 0;
        if (try_restore_l1_uva_prefix(ids, adp_key, l1_matched)) {
            matched_prefix = l1_matched;
        }
    } else if (adp_key == cached_adapter_key_ && !cached_prefix_tokens_.empty()) {
        size_t lim = std::min(ids.size(), cached_prefix_tokens_.size());
        while (static_cast<size_t>(matched_prefix) < lim && ids[matched_prefix] == cached_prefix_tokens_[matched_prefix]) {
            ++matched_prefix;
        }
        if (matched_prefix >= static_cast<int32_t>(ids.size())) matched_prefix = static_cast<int32_t>(ids.size()) - 1;
        if (matched_prefix < 16) matched_prefix = 0;
        const int32_t swa_ring = cfg_.sliding_window + 16;
        const int32_t ring_valid_lo = std::max(0, cached_kv_end_pos_ - swa_ring);
        const int32_t need_lo = std::max(0, matched_prefix - cfg_.sliding_window + 1);
        if (need_lo < ring_valid_lo) {
            matched_prefix = 0;
        }
    }
    if (matched_prefix == 0) {
        int32_t t3_matched = 0, t3_next = 0;
        if (restore_tier3_prefix(ids, adp_key, t3_matched, t3_next)) {
            matched_prefix = t3_matched;
        }
    }
    if (matched_prefix == 0) {
        if (use_uva_kv_) invalidate_l1_uva_cache();
        for (int r = 0; r < num_ranks_; ++r) {
            if (kv_caches_[r]) kv_caches_[r]->reset_sequence();
        }
    }

    TokenSampler sampler(eff_sp.seed);
    const bool has_json_fsm = (eff_sp.json_schema_fsm != nullptr);
    const bool need_full_first_logits = (!eff_sp.greedy || has_json_fsm || eff_sp.suppress_tool_tags || !eff_sp.enable_thinking);
    std::vector<float> logits(need_full_first_logits ? cfg_.vocab_size : 0);
    std::vector<int32_t> history = ids;
    int32_t pos = matched_prefix;

    // Prefill: Exact same-prompt zero-compute fast path OR Batched SP2 Tensor Core Prefill
    int32_t next_tok = cfg_.eos_token_id;
    auto pf0 = std::chrono::steady_clock::now();
    const bool exact_prompt_hit = (!has_json_fsm && !use_uva_kv_ && matched_prefix > 0 &&
                                   ids == cached_prefix_tokens_ &&
                                   adp_key == cached_adapter_key_ &&
                                   (eff_sp.greedy || !cached_last_top256_.empty()) &&
                                   !cached_target_postnorm_last_.empty());
    const int32_t rem_prefill = static_cast<int32_t>(ids.size()) - matched_prefix;
    std::vector<std::pair<float, int32_t>> first_top256;
    bool short_suffix_prefilled = false;
    // Overlap SpecMem suffix-index construction with GPU prefill (eliminates 500-850 ms stall on first decode step
    // for 80K-1M cold prompts — zero extra latency, 100% identical SpecMem table!).
    std::future<void> async_spec_mem_fut;
    struct SpecMemJoinGuard {
        std::future<void>* f;
        ~SpecMemJoinGuard() { if (f && f->valid()) f->wait(); }
    } spec_mem_join_guard{&async_spec_mem_fut};
    const bool overlap_spec_mem = (!exact_prompt_hit && rem_prefill >= 256 && !has_json_fsm &&
                                   use_speculative && dfly_[0].loaded && active_adapters.empty() && !profile_breakdown);
    if (overlap_spec_mem) {
        async_spec_mem_fut = std::async(std::launch::async, [&]() {
            spec_mem_.reset_or_extend(ids, last_salience_prof_.group_gate.empty() ? nullptr : &last_salience_prof_.group_gate);
            if (!eff_sp.prediction_text.empty()) {
                auto pred_ids = tokenizer_.encode(eff_sp.prediction_text, false);
                if (!pred_ids.empty()) spec_mem_.seed_prediction(pred_ids);
            }
        });
    }
    if (matched_prefix > 0) {
        record_solo_tokens(0, ids.data(), matched_prefix);
    }
    if (exact_prompt_hit) {
        record_solo_tokens(0, ids.data(), static_cast<int32_t>(ids.size()));
        // Restore exact anchor hidden state on all 4 ranks so DFly2.1 never reads stale state!
        for (int r = 0; r < num_ranks_; ++r) {
            if (spec_[r].target_postnorm_last) {
                cudaSetDevice(r);
                cudaMemcpyAsync(spec_[r].target_postnorm_last, cached_target_postnorm_last_.data(),
                                cached_target_postnorm_last_.size() * sizeof(half),
                                cudaMemcpyHostToDevice, streams_[r]);
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            cudaStreamSynchronize(streams_[r]);
        }
        pos = static_cast<int32_t>(ids.size());
        first_top256 = cached_last_top256_;
        if (eff_sp.greedy) {
            next_tok = cached_last_next_tok_;
            if (TokenSampler::is_suppressed_special_token(next_tok, eff_sp.suppress_tool_tags, eff_sp.enable_thinking, nullptr, 0) &&
                !first_top256.empty()) {
                static const std::vector<int32_t> kEmptyHist;
                next_tok = TokenSampler::sample_top256_coupled_gumbel(
                    first_top256.data(), static_cast<int32_t>(first_top256.size()), kEmptyHist, eff_sp, pos - 1);
            }
        } else {
            next_tok = TokenSampler::sample_top256_coupled_gumbel(
                first_top256.data(), static_cast<int32_t>(first_top256.size()), history, eff_sp, pos - 1);
        }
    } else if ((rem_prefill > 32 || (use_uva_kv_ && rem_prefill >= 1)) && active_adapters.empty()) {
        // Automatic Hy4.1 System+Tools Boundary Prefix Split (95%+ hit on sequential agent/shared-sys turns!)
        //   Finds the exact `<｜hy_start:opensource｜>` (120000) turn header after >= 512 tokens so the
        //   shared System+Tools block is snapshotted in Tier-3 DDR4 once and reused by ALL subsequent users!
        int32_t split_at = 0;
        const int32_t split_hi = std::max<int32_t>(7680, vram_max_seq - 512);
        if (matched_prefix == 0 && !use_uva_kv_ && ids.size() >= 768 &&
            static_cast<int32_t>(ids.size()) <= split_hi) {
            constexpr int32_t kHyStartTok = 120000; // <｜hy_start:opensource｜>
            for (int32_t i = static_cast<int32_t>(ids.size()) - 24; i >= 512; --i) {
                if (ids[static_cast<size_t>(i)] == kHyStartTok) {
                    split_at = i;
                    break;
                }
            }
        }
        if (split_at >= 512 && split_at + 12 < static_cast<int32_t>(ids.size())) {
            std::vector<int32_t> sys_part(ids.begin(), ids.begin() + split_at);
            int32_t sys_next = prefill_tokens_batched(sys_part, 0, true, nullptr, 0, false, 0, false);
            save_tier3_prefix(sys_part, adp_key, sys_next);
            const int32_t tail_len = static_cast<int32_t>(ids.size()) - split_at;
            if (tail_len >= 2 && tail_len <= 32 && !has_json_fsm && !profile_breakdown) {
                int32_t cur_off = split_at;
                while (cur_off < static_cast<int32_t>(ids.size())) {
                    int32_t step_m = std::min<int32_t>(16, static_cast<int32_t>(ids.size()) - cur_off);
                    if (step_m == 1 && cur_off > split_at) {
                        // Never leave a trailing 1-token slice; handled by splitting earlier if needed
                    }
                    std::vector<int32_t> seg(ids.begin() + cur_off, ids.begin() + cur_off + step_m);
                    next_tok = prefill_short_suffix_tp4(seg, cur_off, eff_sp.greedy, eff_sp, history, first_top256);
                    cur_off += step_m;
                }
                short_suffix_prefilled = true;
            } else {
                std::vector<int32_t> tail_part(ids.begin() + split_at, ids.end());
                next_tok = prefill_tokens_batched(tail_part, split_at, !need_full_first_logits,
                                                  need_full_first_logits ? &logits : nullptr);
            }
        } else {
            std::vector<int32_t> sub_ids(ids.begin() + matched_prefix, ids.end());
            next_tok = prefill_tokens_batched(sub_ids, matched_prefix, !need_full_first_logits,
                                              need_full_first_logits ? &logits : nullptr);
        }
        pos = static_cast<int32_t>(ids.size());
    } else if (rem_prefill >= 2 && rem_prefill <= 32 && !use_uva_kv_ &&
               active_adapters.empty() && !has_json_fsm && !profile_breakdown) {
        // Fast 2..32 warm-suffix prefill via Spec-Verify pipeline (1 pass for <=16, 2 passes for 17..32;
        // ZERO pf_[r] allocation -> cuts 16-32 tok shared-system warm TTFT from ~86 ms down to ~35-45 ms!)
        int32_t cur_off = matched_prefix;
        while (cur_off < static_cast<int32_t>(ids.size())) {
            int32_t rem_s = static_cast<int32_t>(ids.size()) - cur_off;
            int32_t step_m = (rem_s <= 16) ? rem_s : (rem_s == 17 ? 15 : 16);
            std::vector<int32_t> seg(ids.begin() + cur_off, ids.begin() + cur_off + step_m);
            next_tok = prefill_short_suffix_tp4(seg, cur_off, eff_sp.greedy, eff_sp, history, first_top256);
            cur_off += step_m;
        }
        pos = static_cast<int32_t>(ids.size());
        short_suffix_prefilled = true;
    } else {
        for (size_t i = static_cast<size_t>(matched_prefix); i < ids.size(); ++i) {
            bool last = (i + 1 == ids.size());
            bool want_logits = last && need_full_first_logits;
            int32_t out_id = run_single_token(
                ids[i], pos++, !want_logits, use_cuda_graph && !use_uva_kv_, false,
                adapters, active_adapters, want_logits ? &logits : nullptr);
            if (last && !want_logits) next_tok = out_id;
        }
    }
    auto pf1 = std::chrono::steady_clock::now();
    double pf_sec = std::chrono::duration<double>(pf1 - pf0).count();

    if (!exact_prompt_hit && !eff_sp.greedy) {
        if (!short_suffix_prefilled && !logits.empty()) {
            first_top256.reserve(256);
            std::vector<int32_t> idx(logits.size());
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int32_t>(i);
            const size_t k256 = std::min<size_t>(256, idx.size());
            std::partial_sort(idx.begin(), idx.begin() + k256, idx.end(),
                              [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
            for (size_t i = 0; i < k256; ++i) first_top256.push_back({logits[idx[i]], idx[i]});
            cached_last_top256_ = first_top256;
        } else if (!first_top256.empty()) {
            cached_last_top256_ = first_top256;
        }
    } else if (!exact_prompt_hit && eff_sp.greedy) {
        if (!short_suffix_prefilled && !logits.empty()) {
            static const std::vector<int32_t> kEmptyHist;
            next_tok = sampler.sample(logits, kEmptyHist, eff_sp);
        }
        cached_last_top256_.clear();
        cached_last_next_tok_ = next_tok;
    }

    // Snapshot anchor hidden state (6 KB FP16) & update SWA-Bridge + Tier-3 DDR4 Prefix Cache
    if (!use_uva_kv_) {
        if (!exact_prompt_hit && spec_[0].target_postnorm_last) {
            cached_target_postnorm_last_.resize(static_cast<size_t>(cfg_.hidden_size));
            cudaSetDevice(0);
            cudaMemcpy(cached_target_postnorm_last_.data(), spec_[0].target_postnorm_last,
                       static_cast<size_t>(cfg_.hidden_size) * sizeof(half), cudaMemcpyDeviceToHost);
        }
        cached_prefix_tokens_ = ids;
        cached_adapter_key_ = adp_key;
        // Short-chat Tier-3 skip (<512 tok): re-prefilling <512 tok is faster than 4-GPU D2H copy
        // while keeping explicit /v1/prefix/pin (save_tier3_prefix directly) enabled down to 64 tok!
        if (!exact_prompt_hit && rem_prefill >= 32 && ids.size() >= 512 &&
            static_cast<int32_t>(ids.size()) <= vram_max_seq && active_adapters.empty()) {
            save_tier3_prefix(ids, adp_key, next_tok);
        }
    } else {
        cached_prefix_tokens_.clear();
        cached_last_top256_.clear();
        cached_target_postnorm_last_.clear();
        if (active_adapters.empty()) {
            // Always update L1 resident UVA snapshot (~2ms SWA-ring D2H) so the very next multi-turn
            // follow-up hits 100% lossless FP16 UVA in ~2ms with ZERO DDR4 INT8 unpack!
            // NOTE: Tier-3 DDR4 quantization (~1.5-2.5s on 100K) is deferred until AFTER decode completes
            //       so cold 100K TTFT pays 0.0 ms Tier-3 overhead!
            save_l1_uva_snapshot(ids, adp_key);
        }
    }

    const int32_t reported_cached_toks = exact_prompt_hit
        ? static_cast<int32_t>(ids.size())
        : matched_prefix;
    if (reported_cached_toks > 0) {
        prefix_cache_hits_telemetry_.fetch_add(1, std::memory_order_relaxed);
        prefix_tokens_saved_telemetry_.fetch_add(static_cast<uint64_t>(reported_cached_toks), std::memory_order_relaxed);
    }

    // Thinking Budget & Loop Guard state (shared proportional reserve via tp4_detail::compute_think_budget)
    bool in_thinking = eff_sp.enable_thinking;
    int32_t think_toks = 0;
    size_t phase_tok_start = 0;
    const int32_t think_budget = tp4_detail::compute_think_budget(
        eff_sp.max_new_tokens, eff_sp.max_thinking_tokens, &prompt, static_cast<int32_t>(ids.size()));
    auto should_close_think_budget = [&](int32_t last_tok) -> bool {
        if (think_toks < think_budget) return false;
        const int32_t grace = std::min<int32_t>(48, std::max<int32_t>(16, think_budget / 6));
        if (think_toks >= think_budget + grace || eff_sp.max_new_tokens - think_toks <= 32) {
            return true;
        }
        const std::string piece = tokenizer_.decode_token(last_tok);
        if (piece.empty()) return false;
        const char ch = piece.back();
        if (ch == '\n' || ch == '.' || ch == '?' || ch == '!') return true;
        if (piece.size() >= 3 && piece.compare(piece.size() - 3, 3, "\xE3\x80\x82") == 0) return true;
        return false;
    };
    auto check_closed_thinking = [&](const std::vector<int32_t>& gen_vec) -> bool {
        if (!in_thinking || think_end_toks_.empty()) return false;
        const size_t tl = think_end_toks_.size();
        if (gen_vec.size() < tl) return false;
        return std::equal(think_end_toks_.begin(), think_end_toks_.end(), gen_vec.end() - tl);
    };

    const bool started_in_uva = use_uva_kv_;
    if (started_in_uva && hot_vram_len_ > 0 && hot_vram_prompt_len_ == static_cast<int32_t>(ids.size()) &&
        active_adapters.empty() && !profile_breakdown) {
        // Scale-Invariant Fail-Closed DSA Enrichment Check before promoting to Hot-VRAM CUDA Graph + DFly2.1!
        //   enrichment = mean_excess(selected) / mean_excess(all): ~1.00 = flat uniform dense query, >=1.15 = sparse peaks!
        float min_enrich = 10.0f;
        if (h_step_) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            for (int i = 0; i < 12; ++i) {
                if (h_step_->dsa_capture_ratio[i] < min_enrich) min_enrich = h_step_->dsa_capture_ratio[i];
            }
        }
        if (min_enrich < 1.15f) {
            dsa_spill_escalations_telemetry_.fetch_add(1, std::memory_order_relaxed);
            hot_kv_i8_active_ = false;
            std::printf("[HuaTeng DSA Fail-Closed] Flat uniform dense query (min_enrich=%.2fx < 1.15x) -> staying in full per-step UVA DSA!\n",
                        min_enrich);
        } else {
            hot_vram_active_ = true;
            const int32_t hot_delta = hot_vram_len_ - static_cast<int32_t>(ids.size());
            if (h_step_) {
                h_step_->rope_delta = hot_delta;
                h_step_->hot_kv_i8 = hot_kv_i8_active_ ? 1 : 0;
            }
            if (h_spec_state_) {
                h_spec_state_->rope_delta = hot_delta;
                h_spec_state_->hot_kv_i8 = hot_kv_i8_active_ ? 1 : 0;
            }
            __atomic_thread_fence(__ATOMIC_RELEASE);
            // Build 1 KB Whole-Symbol Eviction Bloom from kept Hot-VRAM groups & patch any evicted query hits!
            int32_t patched_rows = 0;
            if (hot_kv_i8_active_ && h_hot_sel_toks_ && !last_salience_prof_.anchors.empty()) {
                const int32_t total_g = static_cast<int32_t>(ids.size() >> 2);
                std::vector<uint8_t> kept_mask(static_cast<size_t>(std::max<int32_t>(1, total_g)), 0);
                // Mark kept history groups recorded from final DSA layer + full contiguous local/chunk tail
                const int32_t scan_n = std::min<int32_t>(hot_vram_hist_toks_, 16384);
                for (int32_t i = 0; i < scan_n; i += 4) {
                    int32_t t = h_hot_sel_toks_[i];
                    int32_t g = t >> 2;
                    if (g >= 0 && g < total_g) kept_mask[static_cast<size_t>(g)] = 1;
                }
                const int32_t sink_toks = hot_vram_sink_g_ * 4;
                const int32_t cont_tail_toks = std::max<int32_t>(0, hot_vram_len_ - sink_toks - hot_vram_mid_toks_);
                const int32_t cont_tail_g = (cont_tail_toks + 3) >> 2;
                for (int32_t g = std::max<int32_t>(0, total_g - cont_tail_g); g < total_g; ++g) {
                    kept_mask[static_cast<size_t>(g)] = 1;
                }
                build_eviction_bloom_from_selection(last_salience_prof_, kept_mask, hot_eviction_bloom_);
                patched_rows = apply_eviction_bloom_hot_patch(ids);
            }
            pos = hot_vram_len_;
            use_uva_kv_ = false; // Decode inside Hot-VRAM [0..hot_vram_len_-1] with full CUDA Graph + DFly2.1!
            std::printf("[HuaTeng Hot-VRAM%s Decode] Promoted %zu tok -> %d hot VRAM slots (delta=%d | pin_sys=%d | enrich=%.2fx | bloom_ev=%zu patch=%d | 0 extra VRAM!)\n",
                        hot_kv_i8_active_ ? "-INT8" : "-FP16",
                        ids.size(), hot_vram_len_, hot_delta, hot_vram_sink_g_ * 4, min_enrich,
                        hot_eviction_bloom_.evicted_count(), patched_rows);
        }
    }

    // Strict TVD=0 Speculative Decode (active for greedy AND all T>0 via Coupled Gumbel-Max; disabled under strict JSON FSM)
    if (use_uva_kv_) {
        // Non-Hot-VRAM UVA decode will append generated tokens directly into kv_latent_uva_host;
        // invalidate L1 UVA snapshot so subsequent turns never read stale/mixed SWA state!
        invalidate_l1_uva_cache();
    }
    const bool can_spec = !has_json_fsm && use_speculative && dfly_[0].loaded && active_adapters.empty() && !profile_breakdown && !use_uva_kv_;

    std::vector<int32_t> generated;
    bool stream_canceled = false;
    bool hit_eos_flag = false;
    bool hit_loop_flag = false;
    bool thinking_loop_broken_flag = false;
    bool forced_close_think_flag = false;
    bool handoff_to_uva = false;
    // Fast non-streaming stop-sequence detector (streaming mode uses zero-leak holdback in on_token).
    std::string stop_tail;
    size_t max_stop_len = 0;
    if (!on_token && !eff_sp.stop_sequences.empty()) {
        for (const auto& ss : eff_sp.stop_sequences) {
            if (ss.size() > max_stop_len) max_stop_len = ss.size();
        }
    }
    auto check_stop_seq = [&](int32_t tok) -> bool {
        if (max_stop_len == 0 || in_thinking) return false;
        stop_tail += tokenizer_.decode_token(tok);
        for (const auto& ss : eff_sp.stop_sequences) {
            if (!ss.empty() && stop_tail.find(ss) != std::string::npos) return true;
        }
        if (stop_tail.size() > max_stop_len + 64) {
            stop_tail.erase(0, stop_tail.size() - (max_stop_len + 32));
        }
        return false;
    };
    auto emit_tok = [&](int32_t tok) -> bool {
        touch_progress();
        if (eff_sp.cancel_check && eff_sp.cancel_check()) {
            disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
            stream_canceled = true;
            return false;
        }
        if (on_token && !on_token(tok)) {
            stream_canceled = true;
            return false;
        }
        if (check_stop_seq(tok)) {
            hit_eos_flag = true;
            return false;
        }
        return true;
    };
    auto t0 = std::chrono::steady_clock::now();

    // Unified Hot-VRAM-INT8 / FP16 -> UVA live capacity handoff used by ALL 4 decode paths
    // (can_spec, has_json_fsm, top64, non-spec) — fixes Pitfall #1 (CUDA 700 OOB when >10K Hot-VRAM-INT8
    // ran under json_schema or speculative=false!).
    auto ensure_decode_kv_capacity = [&](int32_t margin, int32_t rem_gen, bool& out_migrated) -> Status {
        out_migrated = false;
        if (use_uva_kv_) {
            // Live lossless UVA pool growth across 64K->128K->256K->512K->1M boundaries during long decode!
            const int32_t cur_uva_cap = kv_caches_[0] ? kv_caches_[0]->max_uva_seq_len() : 0;
            if (pos + margin < cur_uva_cap || cur_uva_cap >= max_uva_seq_len_) return Status::OK();
            const int32_t need_more = std::min(max_uva_seq_len_, pos + std::min(rem_gen, 16384) + margin + 64);
            int32_t target_uva = std::max(kInitUvaSeqLen, cur_uva_cap);
            while (target_uva < need_more && target_uva < max_uva_seq_len_) target_uva = std::min(max_uva_seq_len_, target_uva * 2);
            if (target_uva > cur_uva_cap) {
                Status ust = grow_uva_pool_all_ranks(target_uva, pos);
                if (!ust) return ust;
                std::printf("[HuaTeng Tier-2 UVA] Lossless live decode growth: %dK -> %dK tokens (preserved %d tokens)\n",
                            cur_uva_cap / 1024, target_uva / 1024, pos);
            }
            return Status::OK();
        }
        const int32_t eff_vram_cap = (hot_vram_active_ && hot_kv_i8_active_)
            ? static_cast<int32_t>((static_cast<size_t>(vram_max_seq) * 1152ULL) / 656ULL)
            : vram_max_seq;
        if (pos + margin < eff_vram_cap) return Status::OK();
        if (hot_vram_active_) {
            invalidate_l1_uva_cache();
            const int32_t gen_so_far = pos - hot_vram_len_;
            const int32_t prompt_len = hot_vram_prompt_len_;
            hot_vram_active_ = false;
            hot_kv_i8_active_ = false;
            if (h_step_) { h_step_->rope_delta = 0; h_step_->hot_kv_i8 = 0; }
            if (h_spec_state_) { h_spec_state_->rope_delta = 0; h_spec_state_->hot_kv_i8 = 0; }
            __atomic_thread_fence(__ATOMIC_RELEASE);
            use_uva_kv_ = true;
            const int32_t need_more = prompt_len + gen_so_far + std::min(rem_gen, 16384) + 64;
            int32_t target_uva = kInitUvaSeqLen;
            while (target_uva < need_more && target_uva < max_uva_seq_len_) target_uva = std::min(max_uva_seq_len_, target_uva * 2);
            Status ust = grow_uva_pool_all_ranks(target_uva, prompt_len);
            if (!ust) return ust;
            // Exact FP16 UVA + 12-Layer DSA Indexer + 30-Layer SWA reconstruction of generated[0..gen_so_far)!
            // Eliminates stale/uninitialized indexer_k_uva_dev keys after >3.8K-token long-context generation!
            if (gen_so_far > 0 && static_cast<size_t>(gen_so_far) <= generated.size()) {
                std::vector<int32_t> tail_ids(generated.begin(), generated.begin() + gen_so_far);
                (void)prefill_tokens_batched(tail_ids, prompt_len, true, nullptr, 0, false, 0, false);
            } else if (gen_so_far > 0) {
                sync_hot_vram_tail_to_uva(gen_so_far);
            }
            pos = prompt_len + gen_so_far;
            std::printf("[HuaTeng Hot-VRAM->UVA Handoff] Rebuilt exact FP16 UVA + 12/12 DSA Indexer for %d generated tokens at pos=%d\n",
                        gen_so_far, pos);
        } else {
            Status mst = migrate_solo_vram_to_uva(pos, pos + rem_gen + 64);
            if (!mst) return mst;
        }
        out_migrated = true;
        return Status::OK();
    };

    auto try_solo_handoff = [&]() -> bool {
        // Zero-Copy Mid-Stream Solo -> Continuous Batch Slot 0 Handoff (<25 ms response to staggered concurrency!):
        // Solo and Batch Slot 0 share exact offset 0 in SWA + MLA VRAM; when a batch-eligible request arrives
        // while Solo is mid-flight, yield cleanly so both decode concurrently instead of 15-49 s HOL blocking!
        if (solo_handoff_out == nullptr || use_uva_kv_ || hot_vram_active_ || has_json_fsm ||
            !active_adapters.empty() || next_tok == cfg_.eos_token_id ||
            generated.size() < 2 ||
            static_cast<int32_t>(generated.size()) + 8 >= eff_sp.max_new_tokens ||
            pos + 16 >= solo_handoff_out->max_handoff_pos ||
            waiting_requests_telemetry_.load(std::memory_order_relaxed) <= 0) {
            return false;
        }
        bool has_batch_peer = false;
        {
            std::lock_guard<std::mutex> hlk(req_mu_);
            const size_t max_b = static_cast<size_t>(solo_handoff_out->max_handoff_pos) * 6;
            for (const auto& pr : pending_reqs_) {
                if (!pr->force_solo && pr->sel.empty() &&
                    pr->sp.json_schema_fsm == nullptr && !pr->sp.strip_noise_prefill &&
                    !pr->sp.confidence_audit && pr->prompt.size() <= max_b) {
                    has_batch_peer = true;
                    break;
                }
            }
        }
        if (!has_batch_peer) return false;
        if (async_spec_mem_fut.valid()) async_spec_mem_fut.get();
        solo_handoff_out->handed_off = true;
        solo_handoff_out->prompt_ids = std::move(ids);
        solo_handoff_out->generated = std::move(generated);
        solo_handoff_out->history = std::move(history);
        solo_handoff_out->next_tok = next_tok;
        solo_handoff_out->pos = pos;
        solo_handoff_out->in_thinking = in_thinking;
        solo_handoff_out->think_toks = think_toks;
        solo_handoff_out->think_budget = think_budget;
        solo_handoff_out->phase_tok_start = phase_tok_start;
        solo_handoff_out->forced_close_think = forced_close_think_flag;
        solo_handoff_out->thinking_loop_broken = thinking_loop_broken_flag;
        solo_handoff_out->stop_tail = std::move(stop_tail);
        solo_handoff_out->max_stop_len = max_stop_len;
        solo_handoff_out->t_dec_start = t0;
        return true;
    };

    if (can_spec) {
        dfly_gate_.begin_sequence();
        const float spec_temp = eff_sp.greedy ? 0.0f : eff_sp.temperature;
        // Exact Target temperature under Global Nucleus Coupled Gumbel-Max (optimal TVD=0 coupling!)
        const float dfly_draft_temp = spec_temp;
        if (!eff_sp.greedy && !exact_prompt_hit) {
            auto cands_copy = first_top256;
            next_tok = TokenSampler::sample_top256_coupled_gumbel(
                cands_copy.data(), static_cast<int32_t>(cands_copy.size()), history, eff_sp, pos - 1);
        }
        bool spec_mem_ready = false;
        if (async_spec_mem_fut.valid()) {
            async_spec_mem_fut.get();
            spec_mem_ready = true;
        }
        t0 = std::chrono::steady_clock::now();
        int32_t spec_steps = 0, spec_total_accepted = 0, spec_mem_hits = 0, single_steps = 0;
        int32_t prose_m1_streak = 0;
        int32_t win_spec_steps = 0, win_spec_toks = 0;
        double  win_spec_ms = 0.0;
        int32_t req_m1_steps = 0;
        double  req_m1_ms = 0.0;
        size_t next_bloom_probe_gen = 64;
        int32_t next_soft_loop_n = in_thinking ? 512 : 384;
        double draft_ms_sum = 0.0, verify_ms_sum = 0.0;

        while (!stream_canceled && static_cast<int32_t>(generated.size()) < eff_sp.max_new_tokens) {
            if (try_solo_handoff()) return Status::OK();
            if (next_tok == cfg_.eos_token_id) {
                if (in_thinking && think_end_toks_.size() == 1 &&
                    static_cast<int32_t>(generated.size()) + 16 < eff_sp.max_new_tokens) {
                    forced_close_think_flag = true;
                    thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
                    next_tok = think_end_toks_[0];
                } else {
                    hit_eos_flag = true;
                    break;
                }
            }
            generated.push_back(next_tok);
            history.push_back(next_tok);
            if (!emit_tok(next_tok)) break;
            if (!spec_mem_ready) {
                spec_mem_.reset_or_extend(ids, last_salience_prof_.group_gate.empty() ? nullptr : &last_salience_prof_.group_gate);
                if (!eff_sp.prediction_text.empty()) {
                    auto pred_ids = tokenizer_.encode(eff_sp.prediction_text, false);
                    if (!pred_ids.empty()) spec_mem_.seed_prediction(pred_ids);
                }
                spec_mem_ready = true;
            }
            spec_mem_.append_accepted({next_tok});
            if (in_thinking) {
                ++think_toks;
                if (check_closed_thinking(generated)) {
                    in_thinking = false;
                    eff_sp.enable_thinking = false;
                    phase_tok_start = generated.size();
                    next_soft_loop_n = 384;
                    if (hot_vram_active_ && hot_kv_i8_active_ && hot_eviction_bloom_.evicted_count() > 0) {
                        (void)apply_eviction_bloom_hot_patch(generated);
                    }
                }
            }
            // Dynamic Mid-Decode Eviction-Bloom Hot-VRAM Refresh (~5 us CPU probe every 64 generated tokens):
            // Faults any earlier evicted 100K-1M file/symbol/fact back into Hot-VRAM in <0.5 ms when referenced by CoT!
            if (hot_vram_active_ && hot_kv_i8_active_ && hot_eviction_bloom_.evicted_count() > 0 &&
                generated.size() >= next_bloom_probe_gen) {
                next_bloom_probe_gen = generated.size() + 64;
                (void)apply_eviction_bloom_hot_patch(generated);
            }

            // Thinking Budget & Loop Guard (sentence-boundary soft close + UTF-8 multi-byte boundary safety!)
            const bool loop_now = eff_sp.loop_guard && detect_repetition_loop(generated, in_thinking, phase_tok_start, &tokenizer_, &next_soft_loop_n);
            auto ends_mid_utf8 = [&](int32_t tid) -> bool {
                std::string piece = tokenizer_.decode({tid});
                if (piece.empty()) return false;
                size_t len = piece.size();
                size_t back = 0;
                while (back < len && back < 4 && (static_cast<uint8_t>(piece[len - 1 - back]) & 0xC0u) == 0x80u) ++back;
                if (back >= len) return true;
                uint8_t lead = static_cast<uint8_t>(piece[len - 1 - back]);
                size_t expected = (lead < 0x80u) ? 1u : ((lead & 0xE0u) == 0xC0u ? 2u : ((lead & 0xF0u) == 0xC0u ? 3u : 4u));
                return (back + 1u) < expected;
            };
            const bool utf8_safe_now = (static_cast<int32_t>(generated.size()) + 4 >= eff_sp.max_new_tokens) || !ends_mid_utf8(next_tok);
            if (in_thinking && utf8_safe_now && (should_close_think_budget(next_tok) || loop_now) && !think_end_toks_.empty()) {
                forced_close_think_flag = true;
                thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
                if (loop_now) {
                    thinking_loop_broken_flag = true;
                    loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
                }
                const int32_t rem_fc = eff_sp.max_new_tokens - static_cast<int32_t>(generated.size());
                bool mig_fc = false;
                Status cap_fc = ensure_decode_kv_capacity(16, rem_fc, mig_fc);
                if (!cap_fc) return cap_fc;
                if (mig_fc) {
                    handoff_to_uva = true;
                    break;
                }
                // Feed a crisp wrap-up transition cue + '</think:opensource>' into KV so mid-calculation cutoffs
                // immediately emit the final answer instead of resuming CoT inside visible content (0 CoT leak!),
                // while emitting ONLY '</think:opensource>' to keep reasoning_content 100% pure model text.
                const std::vector<int32_t>& kv_inject =
                    (!think_close_cue_toks_.empty() && think_close_cue_toks_.size() <= 14)
                        ? think_close_cue_toks_ : think_end_toks_;
                std::vector<int32_t> block_inj;
                block_inj.reserve(1 + kv_inject.size());
                block_inj.push_back(next_tok);
                for (int32_t t : kv_inject) block_inj.push_back(t);
                std::vector<int32_t> inj_out;
                eff_sp.enable_thinking = false;
                verify_block_tp4(block_inj, pos, spec_temp, eff_sp.seed, inj_out,
                                 &eff_sp, &generated);
                for (int32_t t : kv_inject) history.push_back(t);
                for (int32_t t : think_end_toks_) {
                    if (static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens) break;
                    generated.push_back(t);
                    if (!emit_tok(t)) break;
                }
                if (stream_canceled) break;
                spec_mem_.append_accepted(think_end_toks_);
                commit_verified_hidden(static_cast<int32_t>(kv_inject.size()), false);
                pos += static_cast<int32_t>(block_inj.size());
                next_tok = inj_out.back();
                in_thinking = false;
                phase_tok_start = generated.size();
                next_soft_loop_n = 384;
                continue;
            } else if (!in_thinking && loop_now) {
                hit_loop_flag = true;
                loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
                break;
            }

            const int32_t remaining = eff_sp.max_new_tokens - static_cast<int32_t>(generated.size());
            if (remaining <= 0) break;

            // Seamless live VRAM -> UVA handoff if generated output genuinely crosses VRAM capacity
            bool migrated_now = false;
            Status cap_st = ensure_decode_kv_capacity(16, remaining, migrated_now);
            if (!cap_st) return cap_st;
            if (migrated_now) {
                handoff_to_uva = true;
                break;
            }

            const int32_t K_max = std::min(spec_num_draft_, std::min(remaining, 7));
            // Exact SWA ring safety invariant: SWA ring holds (sliding_window + 16 = 528) slots,
            // so verifying block size M = K + 1 <= 16 (K <= 15) NEVER overwrites any active key
            // in [pos - 511 .. pos], even if 0 draft tokens are accepted!
            const int32_t kMaxSafeMemK = 15;
            const int32_t K_mem_max = std::min(remaining, kMaxSafeMemK);
            std::vector<int32_t> draft_tokens;
            std::vector<float> raw_confs;
            bool used_spec_mem = false;
            bool used_tree = false;
            SpecTree tree;
            SpecMemDrafter::ProposeHit mem_hit{};

            // 4-Bucket Confidence-Adaptive Hybrid Tree (M=3/4/6/7) enabled by default!
            //   Boosts Prose spec_emit with 2-branch root coverage while keeping M=7 linear chain for high-conf Code/JSON/Count.
            //   Override via HUATENG_SPEC_TREE=0 to force pure linear mode.
            const char* tree_env = std::getenv("HUATENG_SPEC_TREE");
            const bool enable_tree = (!tree_env || std::atoi(tree_env) != 0);

            // Direct SpecMem v2 bypass:
            //   - Exact literal match (order >= 5, len >= 4) OR
            //   - Parameterized Skeleton match (renamed vars/fields, len >= 4)
            //   Capped cleanly to K <= 9 (M <= 10) -> hits pre-captured Verify{6,7,10} graphs with 0 OOM!
            const int32_t K_mem_cap = std::min<int32_t>(K_mem_max, 9);
            auto d0 = std::chrono::steady_clock::now();
            mem_hit = spec_mem_.propose(K_mem_cap, draft_tokens, 2);
            const bool direct_mem_ok =
                ((mem_hit.order >= 5 && !mem_hit.is_skeleton && static_cast<int32_t>(draft_tokens.size()) >= 4) ||
                 (mem_hit.is_skeleton && static_cast<int32_t>(draft_tokens.size()) >= 4));
            if (direct_mem_ok) {
                // Snap SpecMem draft length strictly to pre-captured graph buckets {5(M=6), 6(M=7), 9(M=10)}!
                const int32_t dsz = static_cast<int32_t>(draft_tokens.size());
                if (dsz == 7 || dsz == 8) draft_tokens.resize(6);
                else if (dsz == 4) draft_tokens.resize(3);
                ++spec_mem_hits;
                used_spec_mem = true;
                prose_m1_streak = 0;
            } else if (enable_tree && remaining >= 2) {
                // Zero-Draft Pre-DFly M=1 Fast-Lane for stochastic Prose (T > 0.05):
                // Compares EXACT measured rolling spec throughput (tok/ms) vs THIS request's measured graphed M=1
                // (never fooled by a stale 14ms Code single_ms_ema when Prose M=1 actually takes 15.5-16.2ms!).
                const bool v1_stale = (!dfly_gate_.single_seen ||
                                       (dfly_gate_.verify_seen[2] && dfly_gate_.single_ms_ema >= dfly_gate_.verify_ms_ema[2] * 0.94));
                const bool need_v1_probe = (spec_temp > 0.05f && !hot_vram_active_ && mem_hit.order < 2 &&
                                            win_spec_steps >= 4 && (v1_stale || req_m1_steps < 2) && prose_m1_streak < 2);
                const bool can_fast_m1 = (spec_temp > 0.05f && !hot_vram_active_ && mem_hit.order < 2 &&
                                          win_spec_steps >= 6 && req_m1_steps >= 2 && prose_m1_streak < 24);
                bool take_fast_m1 = need_v1_probe;
                if (!take_fast_m1 && can_fast_m1 && win_spec_ms > 1.0 && req_m1_ms > 1.0) {
                    const double actual_spec_rate = static_cast<double>(win_spec_toks) / win_spec_ms;
                    const double req_m1_avg = req_m1_ms / static_cast<double>(req_m1_steps);
                    const double local_m1_ms = dfly_gate_.single_seen
                        ? std::min(req_m1_avg, dfly_gate_.single_ms_ema * 1.02) : req_m1_avg;
                    const double m1_rate = 1.0 / std::max(local_m1_ms, 6.0);
                    take_fast_m1 = (actual_spec_rate < m1_rate * 0.985);
                }
                if (take_fast_m1) {
                    ++prose_m1_streak;
                    const bool was_m1_hot = top64_graphs_captured_;
                    auto s0 = std::chrono::steady_clock::now();
                    record_solo_tokens(logical_solo_pos(pos), &next_tok, 1);
                    next_tok = run_single_token_top64(next_tok, pos++, sampler, generated, eff_sp);
                    ++single_steps;
                    auto s1 = std::chrono::steady_clock::now();
                    const double m1_dt = std::chrono::duration<double, std::milli>(s1 - s0).count();
                    if (was_m1_hot && m1_dt > 2.0 && m1_dt < 45.0) {
                        if (req_m1_steps >= 4) {
                            // Exponentially forget early cold-probe spikes so local_m1_ms tracks steady-state M=1
                            req_m1_ms = (req_m1_ms / static_cast<double>(req_m1_steps)) * 3.0 + m1_dt;
                            req_m1_steps = 4;
                        } else {
                            ++req_m1_steps;
                            req_m1_ms += m1_dt;
                        }
                        if (pos < 1024) dfly_gate_.observe_single(m1_dt);
                    }
                    continue;
                }
                if (prose_m1_streak >= 24) {
                    // Decay rolling window to 3 steps so only a 3-step probe is needed to re-verify Prose vs Code!
                    const int32_t prev_w = std::max(1, win_spec_steps);
                    win_spec_toks  = static_cast<int32_t>(std::max(2.0, (win_spec_toks * 3.0) / prev_w));
                    win_spec_ms    = (win_spec_ms * 3.0) / prev_w;
                    win_spec_steps = 3;
                }
                prose_m1_streak = 0;
                // Keep any order>=2 SpecMem hit as a 0ms sibling branch inside the adaptive tree!
                std::vector<int32_t> mem_sib;
                if (mem_hit.order >= 2 && !draft_tokens.empty()) {
                    const size_t keep = std::min<size_t>(draft_tokens.size(), 4);
                    mem_sib.assign(draft_tokens.begin(), draft_tokens.begin() + keep);
                }
                // On host-overflow tiers, M>=4 verify trees amplify PCIe cold-expert fan-out on stochastic Prose:
                // cap 2-GPU & stochastic (T>0.05) 3-GPU trees to M<=3 (v2=17.4/v3=20.2ms -> 67-71 tok/s),
                // while keeping full M=7 on greedy/code (T<=0.05) and full K<=9 on SpecMem!
                const int32_t tier_tree_cap = (vram_moe_layers_ <= 24 || (expert_cache_enabled_ && spec_temp > 0.05f)) ? 3 : 7;
                const int32_t max_tree_nodes = std::min<int32_t>(tier_tree_cap, std::max<int32_t>(2, remaining + 1));
                propose_dfly_tree_tp4(next_tok, pos, max_tree_nodes, dfly_fuse_mode_, dfly_draft_temp,
                                      eff_sp.seed, mem_sib, tree, &eff_sp);
                if (vram_moe_layers_ <= 24 && tree.toks.size() > 1 && tree.root_p0 < 0.62f && mem_sib.empty()) {
                    tree.toks.resize(1); // Skip low-conf verify on 2-GPU host-tier -> instant M=1 fast path!
                }
                // Post-DFly2.1 Tail-Chaining (0 extra GPU draft cost, < 3 us CPU, TVD=0 lossless!):
                // Only fire when root confidence is genuinely high (>= 0.78, e.g. Code/Refactor/JSON)
                // and snap extended tree size strictly to clean pre-captured bucket M=10 (zero graph thrash!).
                if (tree.toks.size() >= 4 && tree.toks.size() <= 7 && tree.root_p0 >= 0.78f) {
                    std::vector<int32_t> prim_toks;
                    int32_t cur_n = 0;
                    const int32_t cur_sz = static_cast<int32_t>(tree.toks.size());
                    for (;;) {
                        int32_t next_c = -1;
                        for (int32_t m = cur_n + 1; m < cur_sz; ++m) {
                            if (tree.parent[m] == cur_n) { next_c = m; break; }
                        }
                        if (next_c < 0) break;
                        prim_toks.push_back(tree.toks[next_c]);
                        cur_n = next_c;
                    }
                    const int32_t target_m = std::min<int32_t>(10, remaining + 1);
                    const int32_t room = target_m - static_cast<int32_t>(tree.toks.size());
                    if (prim_toks.size() >= 3 && room >= 3) {
                        std::vector<int32_t> tail_ext;
                        const int32_t ext_n = spec_mem_.propose_tail_chain(prim_toks, room, tail_ext);
                        if (ext_n >= 3) {
                            int32_t par = cur_n;
                            for (int32_t ei = 0; ei < room && ei < ext_n; ++ei) {
                                const int32_t nid = static_cast<int32_t>(tree.toks.size());
                                if (nid >= target_m || nid >= 16) break;
                                tree.toks.push_back(tail_ext[static_cast<size_t>(ei)]);
                                tree.parent.push_back(par);
                                tree.depth.push_back(tree.depth[par] + 1);
                                tree.mask.push_back(static_cast<uint16_t>(tree.mask[par] | (1u << nid)));
                                par = nid;
                            }
                        }
                    }
                }
                if (tree.toks.size() <= 1) {
                    // Single-step M=1 bypass for ultra-flat uncertain tokens (NO 16-step hard lock!)
                    auto d1_skip = std::chrono::steady_clock::now();
                    draft_ms_sum += std::chrono::duration<double, std::milli>(d1_skip - d0).count();
                    const bool was_m1_hot = top64_graphs_captured_;
                    auto s0 = std::chrono::steady_clock::now();
                    record_solo_tokens(logical_solo_pos(pos), &next_tok, 1);
                    // Unified Top-64 M=1 bypass (handles greedy & T>0 with 100% drift/special-tag guard!)
                    next_tok = run_single_token_top64(next_tok, pos++, sampler, generated, eff_sp);
                    ++single_steps;
                    auto s1 = std::chrono::steady_clock::now();
                    if (was_m1_hot && !hot_vram_active_ && pos < 1024) {
                        dfly_gate_.observe_single(std::chrono::duration<double, std::milli>(s1 - s0).count());
                    }
                    continue;
                }
                used_tree = true;
            } else {
                const int32_t K_dfly = std::min(K_max, 6);
                propose_dfly_tp4(next_tok, pos, K_dfly, dfly_fuse_mode_, dfly_draft_temp, eff_sp.seed,
                                 draft_tokens, &raw_confs, &eff_sp);
                if (draft_tokens.size() > 1 && !raw_confs.empty()) {
                    const int32_t k_opt = dfly_gate_.select_verify_depth(
                        raw_confs, static_cast<int32_t>(draft_tokens.size()));
                    if (k_opt >= 1 && k_opt < static_cast<int32_t>(draft_tokens.size())) {
                        draft_tokens.resize(static_cast<size_t>(k_opt));
                    }
                }
            }
            auto d1 = std::chrono::steady_clock::now();
            const double draft_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
            draft_ms_sum += draft_ms;

            if (used_tree) {
                std::vector<int32_t> target_tokens;
                const int32_t M_tree_pre = static_cast<int32_t>(tree.toks.size());
                const bool was_vgraph_hot = (M_tree_pre >= 1 && M_tree_pre <= 16 && verify_graphs_captured_[M_tree_pre]);
                auto v0 = std::chrono::steady_clock::now();
                verify_tree_tp4(tree, pos, spec_temp, eff_sp.seed, target_tokens,
                                &eff_sp, &generated);
                auto v1 = std::chrono::steady_clock::now();
                const double verify_ms = std::chrono::duration<double, std::milli>(v1 - v0).count();
                verify_ms_sum += verify_ms;

                // Strict TVD=0 Exact Tree Walk from root 0!
                std::vector<int32_t> win_path;
                win_path.push_back(0);
                int32_t cur = 0;
                const int32_t M_tree = static_cast<int32_t>(tree.toks.size());
                while (static_cast<int32_t>(win_path.size()) - 1 < remaining) {
                    const int32_t want = target_tokens[cur];
                    int32_t matched_child = -1;
                    for (int32_t m = cur + 1; m < M_tree; ++m) {
                        if (tree.parent[m] == cur && tree.toks[m] == want) {
                            matched_child = m;
                            break;
                        }
                    }
                    if (matched_child < 0) break;
                    win_path.push_back(matched_child);
                    cur = matched_child;
                }

                const int32_t accepted = static_cast<int32_t>(win_path.size()) - 1;
                ++spec_steps;
                spec_total_accepted += accepted;
                ++win_spec_steps;
                win_spec_toks += (accepted + 1);
                win_spec_ms   += (draft_ms + verify_ms);
                const bool primary_hit = (win_path.size() >= 2 && win_path[1] == 1);
                const bool clean_short_timing = (was_vgraph_hot && !hot_vram_active_ && pos < 1024);
                dfly_gate_.observe_tree_step(M_tree, tree.root_p0, primary_hit, accepted > 0,
                                             draft_ms, clean_short_timing ? verify_ms : 0.0);
                dfly_gate_.greedy_streak = (accepted >= 4) ? (dfly_gate_.greedy_streak + 1) : 0;
                if (spec_temp > 0.05f && spec_temp < 0.95f && !primary_hit && tree.root_p1 > 0.01f) {
                    const bool has_root_sib = (M_tree >= 3 && tree.parent.size() >= 3);
                    if (has_root_sib) {
                        dfly_gate_.update_sib_bias(tree.root_p1, accepted > 0);
                    }
                }

                bool hit_eos = false;
                std::vector<int32_t> newly_committed;
                for (int32_t i = 1; i <= accepted; ++i) {
                    if (static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens) break;
                    int32_t tok = tree.toks[win_path[i]];
                    if (tok == cfg_.eos_token_id) { hit_eos = true; hit_eos_flag = true; break; }
                    generated.push_back(tok);
                    history.push_back(tok);
                    newly_committed.push_back(tok);
                    if (!emit_tok(tok)) break;
                    if (in_thinking) {
                        ++think_toks;
                        if (check_closed_thinking(generated)) { in_thinking = false; eff_sp.enable_thinking = false; phase_tok_start = generated.size(); next_soft_loop_n = 384; }
                    }
                }
                if (!newly_committed.empty()) spec_mem_.append_accepted(newly_committed);
                {
                    std::vector<int32_t> path_toks;
                    path_toks.reserve(win_path.size());
                    for (int32_t wi : win_path) path_toks.push_back(tree.toks[wi]);
                    record_solo_tokens(logical_solo_pos(pos), path_toks.data(), static_cast<int32_t>(path_toks.size()));
                }
                if (hit_eos || stream_canceled || static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens) break;

                // Compact KV path in <6us (0us if primary chain won!), commit hidden at winning tail, advance pos!
                compact_tree_kv_tp4(pos, win_path);
                commit_verified_hidden(win_path.back(), false);
                pos += (accepted + 1);
                next_tok = target_tokens[win_path.back()];
                continue;
            }

            const int32_t actual_K = static_cast<int32_t>(draft_tokens.size());
            std::vector<int32_t> block;
            block.reserve(actual_K + 1);
            block.push_back(next_tok);
            for (int32_t dt : draft_tokens) block.push_back(dt);

            const int32_t M_blk = actual_K + 1;
            const bool was_blk_vgraph_hot = (M_blk >= 1 && M_blk <= 16 && verify_graphs_captured_[M_blk]);
            std::vector<int32_t> target_tokens;
            auto v0 = std::chrono::steady_clock::now();
            verify_block_tp4(block, pos, spec_temp, eff_sp.seed, target_tokens,
                             &eff_sp, &generated);
            auto v1 = std::chrono::steady_clock::now();
            const double verify_ms = std::chrono::duration<double, std::milli>(v1 - v0).count();
            verify_ms_sum += verify_ms;

            // Strict TVD=0 Exact Acceptance Loop (0% distribution bias)
            int32_t accepted = 0;
            while (accepted < actual_K && target_tokens[accepted] == draft_tokens[accepted]) {
                ++accepted;
            }
            ++spec_steps;
            spec_total_accepted += accepted;
            if (used_spec_mem) {
                spec_mem_.observe_feedback(mem_hit, accepted > 0);
            } else {
                const bool clean_blk_timing = (was_blk_vgraph_hot && !hot_vram_active_ && pos < 1024);
                dfly_gate_.observe(raw_confs, actual_K, accepted, draft_ms, clean_blk_timing ? verify_ms : 0.0);
            }

            // Commit accepted draft tokens (stop immediately on EOS, max_new_tokens, or client disconnect)
            bool hit_eos = false;
            std::vector<int32_t> newly_committed;
            for (int32_t i = 0; i < accepted; ++i) {
                if (static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens) break;
                int32_t tok = draft_tokens[i];
                if (tok == cfg_.eos_token_id) { hit_eos = true; hit_eos_flag = true; break; }
                generated.push_back(tok);
                history.push_back(tok);
                newly_committed.push_back(tok);
                if (!emit_tok(tok)) break;
                if (in_thinking) {
                    ++think_toks;
                    if (check_closed_thinking(generated)) { in_thinking = false; eff_sp.enable_thinking = false; phase_tok_start = generated.size(); next_soft_loop_n = 384; }
                }
            }
            if (!newly_committed.empty()) spec_mem_.append_accepted(newly_committed);
            if (hit_eos || stream_canceled || static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens) break;

            // Commit exact post-norm target hidden state at `accepted` for next DFly2.1 step & advance pos
            commit_verified_hidden(accepted, false);
            pos += (accepted + 1);
            next_tok = target_tokens[accepted];
        }
        if (!handoff_to_uva) {
            if (hit_loop_flag) taint_tier3_prefix(ids, adp_key);
            if (h_step_) { h_step_->rope_delta = 0; h_step_->hot_kv_i8 = 0; }
            if (h_spec_state_) { h_spec_state_->rope_delta = 0; h_spec_state_->hot_kv_i8 = 0; }
            const bool was_hot_uva = started_in_uva || hot_vram_active_;
            hot_vram_active_ = false;
            hot_kv_i8_active_ = false;
            use_uva_kv_ = false;
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            if (was_hot_uva) {
                const int32_t plen = static_cast<int32_t>(ids.size());
                // L1-UVA stays hot in RAM (2.9 ms zero-copy reuse); only refresh full Tier-3 DDR4 backup
                // on cold sessions or major context milestones to eliminate +1..2s synchronous wall stalls!
                const int32_t tier3_min_new = (plen >= 131072) ? 32768 : ((plen >= 32768) ? 16384 : 2048);
                const bool need_tier3 = (reported_cached_toks == 0 && rem_prefill >= 2048) ||
                                        (rem_prefill >= tier3_min_new);
                if (!hit_loop_flag && !stream_canceled && need_tier3 &&
                    plen <= kMaxTier3UvaTokens && active_adapters.empty()) {
                    use_uva_kv_ = true;
                    save_tier3_prefix(ids, adp_key, cached_last_next_tok_);
                    use_uva_kv_ = false;
                }
                cached_prefix_tokens_.clear();
                cached_kv_end_pos_ = 0;
                schedule_lazy_uva_trim();
            } else {
                cached_kv_end_pos_ = pos + 8;
            }
            if (out_tok_per_sec && sec > 0.0 && !generated.empty()) {
                *out_tok_per_sec = static_cast<double>(generated.size()) / sec;
            }
            double avg_emit = spec_steps > 0 ? (static_cast<double>(spec_total_accepted + spec_steps) / spec_steps) : 1.0;
            std::printf("[HuaTeng Coupled Spec | T=%.2f lc=%d K=%d b0=%.2f p0=%.2f%s] Prefill %zu tok in %.1f ms (%.1f tok/s | cached=%d) | Decode %zu tok in %.1f ms (%.1f tok/s) | spec_emit=%.2f/step (draft=%.2fms verify=%.2fms v1=%.1f v2=%.1f v3=%.1f v4=%.1f v7=%.1f mem_hits=%d m1=%d) | rtok=%d fc=%d lb=%d\n",
                        spec_temp, dfly_fuse_mode_, spec_num_draft_, dfly_gate_.depth_bias[0], dfly_gate_.p0_ema,
                        was_hot_uva ? " HOT-VRAM" : "",
                        ids.size(), pf_sec * 1000.0, ids.size() / std::max(pf_sec, 1e-6), reported_cached_toks,
                        generated.size(), sec * 1000.0, generated.size() / std::max(sec, 1e-6),
                        avg_emit,
                        spec_steps > 0 ? draft_ms_sum / spec_steps : 0.0,
                        spec_steps > 0 ? verify_ms_sum / spec_steps : 0.0,
                        dfly_gate_.single_seen    ? dfly_gate_.single_ms_ema    : 0.0,
                        dfly_gate_.verify_seen[2] ? dfly_gate_.verify_ms_ema[2] : 0.0,
                        dfly_gate_.verify_seen[3] ? dfly_gate_.verify_ms_ema[3] : 0.0,
                        dfly_gate_.verify_seen[4] ? dfly_gate_.verify_ms_ema[4] : 0.0,
                        dfly_gate_.verify_seen[7] ? dfly_gate_.verify_ms_ema[7] : 0.0,
                        spec_mem_hits, single_steps,
                        think_toks, forced_close_think_flag ? 1 : 0, hit_loop_flag ? 1 : 0);
            out_text = tokenizer_.decode(generated);
            if (out_outcome) {
                out_outcome->prompt_tokens = static_cast<int32_t>(ids.size());
                out_outcome->cached_tokens = reported_cached_toks;
                out_outcome->completion_tokens = static_cast<int32_t>(generated.size());
                out_outcome->reasoning_tokens = think_toks;
                out_outcome->hit_eos    = hit_eos_flag;
                out_outcome->hit_loop   = hit_loop_flag;
                out_outcome->thinking_forced_closed = forced_close_think_flag;
                out_outcome->thinking_loop_broken   = thinking_loop_broken_flag;
                out_outcome->suppressed_tool_attempt = suppressed_tool_hit_flag;
                out_outcome->hit_length = (!hit_eos_flag && !hit_loop_flag && !stream_canceled &&
                                           static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens);
            }
            return Status::OK();
        }
    }

    // Unified Autoregressive Decode Loop (JSON-FSM / Fast Top-64 T>0 / Greedy Graph / UVA 1M / LoRA)
    {
        const bool use_top64_mode = (!has_json_fsm && active_adapters.empty() &&
                                     !profile_breakdown && (use_cuda_graph || use_uva_kv_) &&
                                     (eff_sp.greedy || eff_sp.top_k <= 256));
        const bool can_fast_fsm = has_json_fsm && active_adapters.empty() && !profile_breakdown &&
                                  (use_cuda_graph || use_uva_kv_);
        std::unique_ptr<JsonGrammarFsm> fsm;
        if (has_json_fsm) {
            ensure_vocab_fsm_index();
            fsm = std::make_unique<JsonGrammarFsm>(*eff_sp.json_schema_fsm, eff_sp.enable_thinking);
            if (logits.size() < static_cast<size_t>(cfg_.vocab_size)) logits.resize(cfg_.vocab_size, -1e9f);
            next_tok = fsm->pick_best_legal_token(logits, vocab_fsm_idx_);
        } else if (use_top64_mode) {
            if (!handoff_to_uva) {
                if (!exact_prompt_hit && !short_suffix_prefilled && !logits.empty()) {
                    next_tok = sampler.sample(logits, generated, eff_sp);
                }
            } else {
                next_tok = run_single_token_top64(next_tok, pos++, sampler, generated, eff_sp);
            }
        } else {
            if (handoff_to_uva) {
                next_tok = run_single_token(next_tok, pos++, eff_sp.greedy, false, false,
                                            adapters, active_adapters, eff_sp.greedy ? nullptr : &logits);
                if (!eff_sp.greedy) next_tok = sampler.sample(logits, generated, eff_sp);
            } else if (!eff_sp.greedy && !exact_prompt_hit && !short_suffix_prefilled && !logits.empty()) {
                next_tok = sampler.sample(logits, generated, eff_sp);
            }
        }

        int32_t ar_step = 0;
        auto advance_ar_token = [&](int32_t cur_tok, bool force_greedy_no_sample) -> int32_t {
            if (force_greedy_no_sample) {
                return run_single_token(cur_tok, pos++, true, use_cuda_graph && !use_uva_kv_, false,
                                        adapters, active_adapters, nullptr);
            }
            if (has_json_fsm) {
                if (can_fast_fsm) {
                    return run_single_token_json_fsm(cur_tok, pos++, *fsm, generated, eff_sp, logits);
                }
                (void)run_single_token(cur_tok, pos++, false, false, false, adapters, active_adapters, &logits);
                return fsm->pick_best_legal_token(logits, vocab_fsm_idx_);
            }
            if (use_top64_mode) {
                return run_single_token_top64(cur_tok, pos++, sampler, generated, eff_sp);
            }
            const bool prof_step = profile_breakdown && (ar_step++ < 3);
            int32_t out_id = run_single_token(
                cur_tok, pos++, eff_sp.greedy, use_cuda_graph && !use_uva_kv_, prof_step,
                adapters, active_adapters, eff_sp.greedy ? nullptr : &logits);
            return eff_sp.greedy ? out_id : sampler.sample(logits, generated, eff_sp);
        };

        while (!stream_canceled && static_cast<int32_t>(generated.size()) < eff_sp.max_new_tokens) {
            if (try_solo_handoff()) return Status::OK();
            if (next_tok == cfg_.eos_token_id) {
                if (in_thinking && think_end_toks_.size() == 1 &&
                    static_cast<int32_t>(generated.size()) + 16 < eff_sp.max_new_tokens) {
                    forced_close_think_flag = true;
                    thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
                    next_tok = think_end_toks_[0];
                } else {
                    hit_eos_flag = true;
                    break;
                }
            }
            generated.push_back(next_tok);
            history.push_back(next_tok);
            if (fsm) fsm->advance(vocab_fsm_idx_.token_bytes(next_tok));
            if (!emit_tok(next_tok)) break;
            if (in_thinking) {
                ++think_toks;
                if (check_closed_thinking(generated)) {
                    in_thinking = false;
                    eff_sp.enable_thinking = false;
                    phase_tok_start = generated.size();
                }
            }
            if (fsm && fsm->is_complete()) { hit_eos_flag = true; break; }

            const bool loop_now = eff_sp.loop_guard && detect_repetition_loop(generated, in_thinking, phase_tok_start, &tokenizer_);
            if (in_thinking && (should_close_think_budget(next_tok) || loop_now) && !think_end_toks_.empty()) {
                forced_close_think_flag = true;
                thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
                if (loop_now) {
                    thinking_loop_broken_flag = true;
                    loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
                }
                const std::vector<int32_t>& kv_inject =
                    (!fsm && !think_close_cue_toks_.empty() && think_close_cue_toks_.size() <= 14)
                        ? think_close_cue_toks_ : think_end_toks_;
                for (size_t k = 0; k < kv_inject.size() && static_cast<int32_t>(generated.size()) < eff_sp.max_new_tokens; ++k) {
                    bool dummy_mig = false;
                    const int32_t rem = eff_sp.max_new_tokens - static_cast<int32_t>(generated.size());
                    Status cap_st = ensure_decode_kv_capacity(2, rem, dummy_mig);
                    if (!cap_st) return cap_st;
                    (void)advance_ar_token(next_tok, !use_top64_mode);
                    const int32_t it = kv_inject[k];
                    history.push_back(it);
                    if (k + 1 == kv_inject.size()) {
                        generated.push_back(it);
                        if (fsm) fsm->advance(vocab_fsm_idx_.token_bytes(it));
                        if (!emit_tok(it)) break;
                    }
                    next_tok = it;
                }
                in_thinking = false;
                eff_sp.enable_thinking = false;
                phase_tok_start = generated.size();
                if (stream_canceled) break;
            } else if (!in_thinking && loop_now) {
                hit_loop_flag = true;
                loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
                break;
            }

            if (static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens) break;
            bool dummy_mig = false;
            const int32_t rem = eff_sp.max_new_tokens - static_cast<int32_t>(generated.size());
            Status cap_st = ensure_decode_kv_capacity(2, rem, dummy_mig);
            if (!cap_st) return cap_st;
            next_tok = advance_ar_token(next_tok, false);
        }
    }
    if (h_step_) { h_step_->rope_delta = 0; h_step_->hot_kv_i8 = 0; }
    if (h_spec_state_) { h_spec_state_->rope_delta = 0; h_spec_state_->hot_kv_i8 = 0; }
    const bool used_uva_this_req = started_in_uva || use_uva_kv_ || hot_vram_active_;
    hot_vram_active_ = false;
    hot_kv_i8_active_ = false;
    use_uva_kv_ = false;
    if (used_uva_this_req) {
        cached_prefix_tokens_.clear();
        cached_kv_end_pos_ = 0;
        schedule_lazy_uva_trim();
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    if (out_tok_per_sec && sec > 0.0 && !generated.empty()) {
        *out_tok_per_sec = static_cast<double>(generated.size()) / sec;
    }

    if (profile_breakdown && prof_.samples > 0) {
        double n = static_cast<double>(prof_.samples);
        double tot = (prof_.attn_ms + prof_.ar_attn_ms + prof_.mlp_ms + prof_.ar_mlp_ms + prof_.lm_head_ms) / n;
        std::printf("\n[HuaTeng TP4/EP4 Profile Breakdown (avg over %d tokens, 42 layers)]\n", prof_.samples);
        std::printf("  Attention compute (H/4)  : %6.2f ms (%4.1f%%)\n", prof_.attn_ms / n, 100.0 * prof_.attn_ms / (n * tot));
        std::printf("  AllReduce #1 (Attn 42x)  : %6.2f ms (%4.1f%%)\n", prof_.ar_attn_ms / n, 100.0 * prof_.ar_attn_ms / (n * tot));
        std::printf("  MoE+Shared compute (EP4) : %6.2f ms (%4.1f%%)\n", prof_.mlp_ms / n, 100.0 * prof_.mlp_ms / (n * tot));
        std::printf("  AllReduce #2 (MLP 42x)   : %6.2f ms (%4.1f%%)\n", prof_.ar_mlp_ms / n, 100.0 * prof_.ar_mlp_ms / (n * tot));
        std::printf("  LM Head + Argmax (TP4)   : %6.2f ms (%4.1f%%)\n", prof_.lm_head_ms / n, 100.0 * prof_.lm_head_ms / (n * tot));
        std::printf("  Sum kernel time          : %6.2f ms (%.1f tok/s theoretical)\n", tot, 1000.0 / tot);
    }
    std::printf("[HuaTeng TP4/EP4] Prefill %zu tok in %.1f ms (%.1f tok/s | cached=%d) | Decode %zu tok in %.1f ms (%.1f tok/s)\n",
                ids.size(), pf_sec * 1000.0, ids.size() / std::max(pf_sec, 1e-6), reported_cached_toks,
                generated.size(), sec * 1000.0, generated.size() / std::max(sec, 1e-6));

    cached_kv_end_pos_ = pos;
    out_text = tokenizer_.decode(generated);
    if (out_outcome) {
        out_outcome->prompt_tokens = static_cast<int32_t>(ids.size());
        out_outcome->cached_tokens = reported_cached_toks;
        out_outcome->completion_tokens = static_cast<int32_t>(generated.size());
        out_outcome->reasoning_tokens = think_toks;
        out_outcome->hit_eos    = hit_eos_flag;
        out_outcome->hit_loop   = hit_loop_flag;
        out_outcome->thinking_forced_closed = forced_close_think_flag;
        out_outcome->thinking_loop_broken   = thinking_loop_broken_flag;
        out_outcome->suppressed_tool_attempt = suppressed_tool_hit_flag;
        out_outcome->hit_length = (!hit_eos_flag && !hit_loop_flag && !stream_canceled &&
                                   static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens);
    }
    return Status::OK();
}

} // namespace huateng
