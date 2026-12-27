#include "huateng/hy41_layer.hpp"
#include "huateng/kernels_cuda.hpp"

#include <cuda_runtime.h>

namespace huateng {

Status LayerScratchpad::allocate(int32_t gpu_id) {
    if (cudaSetDevice(gpu_id) != cudaSuccess) {
        return Status::Error("cudaSetDevice failed in LayerScratchpad");
    }
    auto alloc_d = [](auto** p, size_t n) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(**p)) == cudaSuccess;
    };
    if (!alloc_d(&streams_4xD, 4 * 3072) ||
        !alloc_d(&hidden_fp32, 3072) ||
        !alloc_d(&normed_fp16, 3072) ||
        !alloc_d(&branch_out_fp32, 3072) ||
        !alloc_d(&router_logits, 512) ||
        !alloc_d(&topk_ids, 16) ||
        !alloc_d(&topk_weights, 16) ||
        !alloc_d(&latent_in, 1536) ||
        !alloc_d(&expert_mid, 1536) ||
        !alloc_d(&latent_accum, 1536) ||
        !alloc_d(&q_buf, 64 * 256) ||
        !alloc_d(&attn_out, 64 * 256) ||
        !alloc_d(&lora_rank_scratch, 128) ||
        !alloc_d(&d_cold_ids, 16) ||
        !alloc_d(&d_cold_weights, 16)) {
        return Status::Error("cudaMalloc failed in LayerScratchpad");
    }
    if (cudaHostAlloc(&h_topk_ids, 16 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_topk_weights, 16 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        return Status::Error("cudaHostAlloc failed in LayerScratchpad");
    }
    return Status::OK();
}

void LayerScratchpad::free_all(int32_t gpu_id) {
    cudaSetDevice(gpu_id);
    if (streams_4xD)     cudaFree(streams_4xD);
    if (hidden_fp32)     cudaFree(hidden_fp32);
    if (normed_fp16)     cudaFree(normed_fp16);
    if (branch_out_fp32) cudaFree(branch_out_fp32);
    if (router_logits)   cudaFree(router_logits);
    if (topk_ids)        cudaFree(topk_ids);
    if (topk_weights)    cudaFree(topk_weights);
    if (latent_in)       cudaFree(latent_in);
    if (expert_mid)      cudaFree(expert_mid);
    if (latent_accum)    cudaFree(latent_accum);
    if (q_buf)           cudaFree(q_buf);
    if (attn_out)        cudaFree(attn_out);
    if (lora_rank_scratch) cudaFree(lora_rank_scratch);
    if (d_cold_ids)      cudaFree(d_cold_ids);
    if (d_cold_weights)  cudaFree(d_cold_weights);
    if (h_topk_ids)      cudaFreeHost(h_topk_ids);
    if (h_topk_weights)  cudaFreeHost(h_topk_weights);
    *this = LayerScratchpad{};
}

Status run_hy41_moe_sublayer(
    const Hy41Config& cfg,
    const Hy41LayerWeights& w,
    LayerScratchpad& buf,
    TieredMemoryManager& mem,
    MailboxSlot* mailbox,
    const AdapterManager* adapters,
    const AdapterSelection* active_adapters,
    int32_t gpu_id,
    uint64_t step_idx,
    cudaStream_t stream,
    int32_t* out_hot_hits,
    int32_t* out_cold_misses) {
    // 1. RMSNorm on hidden_fp32 -> normed_fp16 [3072]
    cuda_ops::launch_rmsnorm_fp32_to_fp16(
        buf.hidden_fp32, w.post_attention_layernorm, buf.normed_fp16,
        cfg.hidden_size, cfg.rms_norm_eps, stream);

    // 2. Compute Router logits [512] + Sigmoid/Bias Top-16 selection
    cuda_ops::launch_sm75_fp16_gemv(
        w.router_weight, buf.normed_fp16, buf.router_logits,
        cfg.n_routed_experts, cfg.hidden_size, 1.0f, false, stream);
    cuda_ops::launch_sigmoid_topk_router(
        buf.router_logits, w.router_bias, buf.topk_ids, buf.topk_weights,
        cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.routed_scaling_factor, stream);

    // 3. Project 3072 -> 1536 LatentMoE space (only 3 KB!) + optional Hot-Plug LoRA bypass
    cuda_ops::launch_sm75_fp16_gemv(
        w.routed_down_proj, buf.normed_fp16, buf.latent_accum,
        cfg.routed_expert_hidden_size, cfg.hidden_size, 1.0f, false, stream);
    if (adapters && active_adapters) {
        adapters->apply_lora_hooks(
            *active_adapters, w.layer_id, LoraTarget::ROUTED_DOWN_PROJ,
            buf.normed_fp16, buf.latent_accum, buf.lora_rank_scratch, stream);
    }
    // Cast projected latent FP32 -> latent_in FP16 BEFORE zeroing latent_accum for expert summation!
    cuda_ops::launch_fp32_to_fp16(buf.latent_accum, buf.latent_in, cfg.routed_expert_hidden_size, stream);
    cudaMemsetAsync(buf.latent_accum, 0, cfg.routed_expert_hidden_size * sizeof(float), stream);

    // 4. Split Top-16 experts into Hot (L0 VRAM) vs Cold (L1 NUMA RAM via Mailbox)
    cudaMemcpyAsync(buf.h_topk_ids, buf.topk_ids,
                    cfg.num_experts_per_tok * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(buf.h_topk_weights, buf.topk_weights,
                    cfg.num_experts_per_tok * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    int32_t hot_slots[16];
    float   hot_weights[16];
    int32_t cold_ids[16];
    float   cold_weights[16];
    int32_t n_hot = 0, n_cold = 0;

    for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
        int32_t eid = buf.h_topk_ids[k];
        float ew = buf.h_topk_weights[k];
        int32_t slot = mem.query_hot_slot(gpu_id, w.layer_id, eid, step_idx);
        if (slot >= 0) {
            hot_slots[n_hot] = slot;
            hot_weights[n_hot] = ew;
            ++n_hot;
        } else {
            cold_ids[n_cold] = eid;
            cold_weights[n_cold] = ew;
            ++n_cold;
        }
    }

    // 5. Dispatch Cold Experts FIRST via Lock-Free Mailbox so Xeon AVX-512 runs in PARALLEL with GPU!
    if (n_cold > 0 && mailbox) {
        cudaMemcpyAsync(buf.d_cold_ids, cold_ids, n_cold * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(buf.d_cold_weights, cold_weights, n_cold * sizeof(float), cudaMemcpyHostToDevice, stream);
        cuda_ops::launch_mailbox_dispatch(
            mailbox, buf.latent_in, buf.d_cold_ids, buf.d_cold_weights,
            w.layer_id, 1, n_cold, cfg.routed_expert_hidden_size, stream);
    }

    // 6. Execute Hot Experts directly on SM75 GPU while CPU computes Cold Experts!
    const size_t gate_w_bytes = static_cast<size_t>(cfg.moe_intermediate_size) * (cfg.routed_expert_hidden_size / 8) * 4;
    const size_t gate_s_bytes = static_cast<size_t>(cfg.moe_intermediate_size) * (cfg.routed_expert_hidden_size / 128) * 2;
    for (int i = 0; i < n_hot; ++i) {
        const uint8_t* base = static_cast<const uint8_t*>(mem.get_slot_ptr(gpu_id, hot_slots[i]));
        if (!base) continue;
        const auto* Wg = reinterpret_cast<const uint32_t*>(base);
        const auto* Sg = reinterpret_cast<const half*>(base + gate_w_bytes);
        const auto* Wu = reinterpret_cast<const uint32_t*>(base + gate_w_bytes + gate_s_bytes);
        const auto* Su = reinterpret_cast<const half*>(base + 2 * gate_w_bytes + gate_s_bytes);
        const auto* Wd = reinterpret_cast<const uint32_t*>(base + 2 * (gate_w_bytes + gate_s_bytes));
        const auto* Sd = reinterpret_cast<const half*>(base + 3 * gate_w_bytes + 2 * gate_s_bytes);

        cuda_ops::launch_sm75_latent_expert_int4(
            Wg, Sg, Wu, Su, Wd, Sd,
            buf.latent_in, buf.expert_mid, buf.latent_accum,
            cfg.routed_expert_hidden_size, cfg.moe_intermediate_size,
            hot_weights[i], cfg.swiglu_limit, stream);
    }

    // 7. Join CPU Cold Experts via GPU spin-wait + vector reduce (zero cudaDeviceSynchronize!)
    if (n_cold > 0 && mailbox) {
        cuda_ops::launch_mailbox_wait_reduce(
            mailbox, buf.latent_accum, 1, cfg.routed_expert_hidden_size, stream);
    }

    // 8. Optional live Steering Sidecar on post-layer residual hidden_fp32
    if (adapters && active_adapters) {
        adapters->apply_steering_hooks(*active_adapters, w.layer_id, buf.hidden_fp32, cfg.hidden_size, stream);
    }

    if (out_hot_hits) *out_hot_hits += n_hot;
    if (out_cold_misses) *out_cold_misses += n_cold;
    return Status::OK();
}

} // namespace huateng
