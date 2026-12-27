#include "huateng/dfly_drafter.hpp"
#include "huateng/kernels_cuda.hpp"

#include <cstdio>
#include <cstring>

namespace huateng {

namespace {

half* up_fp16(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    size_t n = 1;
    for (auto d : mt->shape) n *= static_cast<size_t>(d);
    std::vector<uint16_t> tmp(n);
    if (mt->dtype == DType::BF16) {
        WeightLoader::convert_bf16_to_fp16(static_cast<const uint16_t*>(mt->host_ptr), tmp.data(), n);
    } else if (mt->dtype == DType::FP16) {
        std::memcpy(tmp.data(), mt->host_ptr, n * 2);
    }
    void* dst = mem.alloc_vram(n * 2, gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, tmp.data(), n * 2, cudaMemcpyHostToDevice);
    return static_cast<half*>(dst);
}

float* up_fp32(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    size_t n = 1;
    for (auto d : mt->shape) n *= static_cast<size_t>(d);
    std::vector<float> tmp(n);
    if (mt->dtype == DType::FP32) {
        std::memcpy(tmp.data(), mt->host_ptr, n * 4);
    } else if (mt->dtype == DType::BF16) {
        const uint16_t* src = static_cast<const uint16_t*>(mt->host_ptr);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&tmp[i], &u, 4);
        }
    }
    void* dst = mem.alloc_vram(n * 4, gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, tmp.data(), n * 4, cudaMemcpyHostToDevice);
    return static_cast<float*>(dst);
}

void* up_raw(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    void* dst = mem.alloc_vram(mt->nbytes, gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, mt->host_ptr, mt->nbytes, cudaMemcpyHostToDevice);
    return dst;
}

} // namespace

Status Dfly2Drafter::load(const Hy41Config& cfg, const WeightLoader& loader,
                          TieredMemoryManager& mem, int32_t gpu_id) {
    cfg_ = cfg;
    gpu_id_ = gpu_id;

    eh_proj_       = up_fp16(loader.find("model.dfly_layers.mtp_fusion.eh_proj.weight"), gpu_id, mem);
    enorm_         = up_fp32(loader.find("model.dfly_layers.mtp_fusion.enorm.weight"), gpu_id, mem);
    hnorm_         = up_fp32(loader.find("model.dfly_layers.mtp_fusion.hnorm.weight"), gpu_id, mem);
    final_norm_    = up_fp32(loader.find("model.dfly_layers.final_norm.weight"), gpu_id, mem);
    lm_head_fp8_   = up_raw(loader.find("model.dfly_layers.lm_head.weight"), gpu_id, mem);
    lm_head_scale_ = up_fp32(loader.find("model.dfly_layers.lm_head.weight_scale"), gpu_id, mem);
    conf_weight_   = up_fp32(loader.find("model.dfly_layers.confidence_head.proj.weight"), gpu_id, mem);
    conf_bias_     = up_fp32(loader.find("model.dfly_layers.confidence_head.proj.bias"), gpu_id, mem);

    layers_.resize(cfg_.dfly_num_layers);
    for (int l = 0; l < cfg_.dfly_num_layers; ++l) {
        std::string p = "model.dfly_layers." + std::to_string(l) + ".";
        auto& w = layers_[l];
        w.input_layernorm          = up_fp32(loader.find(p + "input_layernorm.weight"), gpu_id, mem);
        w.post_attention_layernorm = up_fp32(loader.find(p + "post_attention_layernorm.weight"), gpu_id, mem);
        w.post_proj_norm           = up_fp32(loader.find(p + "self_attn.post_proj_norm.weight"), gpu_id, mem);

        w.q_a_proj          = up_fp16(loader.find(p + "self_attn.q_a_proj.weight"), gpu_id, mem);
        w.q_a_layernorm     = up_fp32(loader.find(p + "self_attn.q_a_layernorm.weight"), gpu_id, mem);
        w.q_b_proj_fp8      = up_raw(loader.find(p + "self_attn.q_b_proj.weight"), gpu_id, mem);
        w.q_b_scale         = up_fp32(loader.find(p + "self_attn.q_b_proj.weight_scale"), gpu_id, mem);
        w.kv_a_proj         = up_fp16(loader.find(p + "self_attn.kv_a_proj_with_mqa.weight"), gpu_id, mem);
        w.kv_a_layernorm    = up_fp32(loader.find(p + "self_attn.kv_a_layernorm.weight"), gpu_id, mem);
        w.kv_b_proj         = up_fp16(loader.find(p + "self_attn.kv_b_proj.weight"), gpu_id, mem);
        w.linear_gate_fp8   = up_raw(loader.find(p + "self_attn.linear_gate.weight"), gpu_id, mem);
        w.linear_gate_scale = up_fp32(loader.find(p + "self_attn.linear_gate.weight_scale"), gpu_id, mem);
        w.o_proj_fp8        = up_raw(loader.find(p + "self_attn.o_proj.weight"), gpu_id, mem);
        w.o_proj_scale      = up_fp32(loader.find(p + "self_attn.o_proj.weight_scale"), gpu_id, mem);
        w.learnable_sink    = up_fp32(loader.find(p + "self_attn.learnable_sink_param"), gpu_id, mem);

        w.mlp_gate_fp8   = up_raw(loader.find(p + "mlp.gate_proj.weight"), gpu_id, mem);
        w.mlp_gate_scale = up_fp32(loader.find(p + "mlp.gate_proj.weight_scale"), gpu_id, mem);
        w.mlp_up_fp8     = up_raw(loader.find(p + "mlp.up_proj.weight"), gpu_id, mem);
        w.mlp_up_scale   = up_fp32(loader.find(p + "mlp.up_proj.weight_scale"), gpu_id, mem);
        w.mlp_down_fp8   = up_raw(loader.find(p + "mlp.down_proj.weight"), gpu_id, mem);
        w.mlp_down_scale = up_fp32(loader.find(p + "mlp.down_proj.weight_scale"), gpu_id, mem);
    }

    d_logits_ = static_cast<float*>(mem.alloc_vram(static_cast<size_t>(cfg_.vocab_size) * 4, gpu_id));
    d_argmax_ = static_cast<int32_t*>(mem.alloc_vram(sizeof(int32_t), gpu_id));
    d_normed_ = static_cast<half*>(mem.alloc_vram(static_cast<size_t>(cfg_.hidden_size) * 2, gpu_id));

    loaded_ = (lm_head_fp8_ != nullptr && final_norm_ != nullptr);
    if (loaded_) {
        std::printf("[HuaTeng DFly2.1] Loaded 5-layer speculative drafter on GPU %d (0 extra KV VRAM)\n", gpu_id);
    }
    return Status::OK();
}

Status Dfly2Drafter::propose_block(const float* target_hidden_fp32,
                                   int32_t anchor_token_id,
                                   int32_t /*position*/,
                                   int32_t num_draft,
                                   std::vector<int32_t>& out_draft_tokens,
                                   cudaStream_t stream) {
    out_draft_tokens.clear();
    if (!loaded_ || !target_hidden_fp32 || num_draft <= 0) return Status::OK();
    cudaSetDevice(gpu_id_);
    // Fast 1-step draft proposal using DFly2.1 private FP8 lm_head
    cuda_ops::launch_rmsnorm_fp32_to_fp16(
        target_hidden_fp32, final_norm_, d_normed_, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
    cuda_ops::launch_sm75_fp8_b128_gemv(
        static_cast<const uint8_t*>(lm_head_fp8_), lm_head_scale_, d_normed_, d_logits_,
        cfg_.vocab_size, cfg_.hidden_size, stream);
    cuda_ops::launch_argmax_fp32(d_logits_, cfg_.vocab_size, d_argmax_, stream);

    int32_t tok = anchor_token_id;
    cudaMemcpyAsync(&tok, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    out_draft_tokens.push_back(tok);
    return Status::OK();
}

int32_t Dfly2Drafter::verify_tvd0(const std::vector<int32_t>& draft_tokens,
                                  const std::vector<int32_t>& target_greedy_tokens,
                                  std::vector<int32_t>& out_accepted) {
    out_accepted.clear();
    const size_t n = std::min(draft_tokens.size(), target_greedy_tokens.size());
    for (size_t i = 0; i < n; ++i) {
        out_accepted.push_back(target_greedy_tokens[i]);
        if (target_greedy_tokens[i] != draft_tokens[i]) {
            break;
        }
    }
    return static_cast<int32_t>(out_accepted.size());
}

} // namespace huateng
