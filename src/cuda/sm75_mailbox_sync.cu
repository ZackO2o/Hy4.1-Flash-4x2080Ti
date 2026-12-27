#include "huateng/kernels_cuda.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

// GPU-side Mailbox dispatch: copies 3KB/token LatentMoE activation + cold expert IDs
// into zero-copy pinned RAM, executes __threadfence_system(), and rings CPU doorbell!
__global__ void mailbox_dispatch_kernel(
    MailboxSlot* __restrict__ slot,
    const half* __restrict__ latent_in_gpu,
    const int32_t* __restrict__ cold_ids_gpu,
    const float* __restrict__ cold_weights_gpu,
    int32_t layer_id,
    int32_t num_tokens,
    int32_t num_cold_tasks,
    int32_t latent_dim) {
    const int tid = threadIdx.x;
    const int total_elems = num_tokens * latent_dim;

    for (int i = tid; i < total_elems; i += blockDim.x) {
        slot->latent_in[i] = __half2float(latent_in_gpu[i]);
    }
    for (int t = tid; t < num_cold_tasks; t += blockDim.x) {
        slot->tasks[t].token_idx = 0; // Single-token decode default; batched tokens pack index in upper bits if needed
        slot->tasks[t].expert_id = cold_ids_gpu[t];
        slot->tasks[t].router_weight = cold_weights_gpu[t];
    }
    __syncthreads();

    if (tid == 0) {
        slot->layer_id = layer_id;
        slot->num_tokens = num_tokens;
        slot->num_tasks = num_cold_tasks;
        slot->cmd = static_cast<uint32_t>(MailboxCmd::COMPUTE_COLD_EXPERTS);
        __threadfence_system(); // Ensure all PCIe writes are visible to Xeon CPUs before doorbell!
        slot->req_epoch = slot->req_epoch + 1;
        __threadfence_system();
    }
}

// GPU-side spin-wait on CPU completion doorbell + vector reduce onto GPU hot-expert accumulator
__global__ void mailbox_wait_reduce_kernel(
    MailboxSlot* __restrict__ slot,
    float* __restrict__ gpu_latent_accum,
    int32_t num_tokens,
    int32_t latent_dim) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint64_t target = slot->req_epoch;
        while (true) {
            uint64_t done = slot->done_epoch;
            __threadfence_system();
            if (done >= target) break;
        }
    }
    __syncthreads();

    const int total_elems = num_tokens * latent_dim;
    for (int i = tid; i < total_elems; i += blockDim.x) {
        gpu_latent_accum[i] += slot->latent_out[i];
    }
}

} // namespace

void launch_mailbox_dispatch(
    MailboxSlot* pinned_slot, const half* latent_in_gpu,
    const int32_t* cold_ids_gpu, const float* cold_weights_gpu,
    int32_t layer_id, int32_t num_tokens, int32_t num_cold_tasks,
    int32_t latent_dim, cudaStream_t stream) {
    mailbox_dispatch_kernel<<<1, 256, 0, stream>>>(
        pinned_slot, latent_in_gpu, cold_ids_gpu, cold_weights_gpu,
        layer_id, num_tokens, num_cold_tasks, latent_dim);
}

void launch_mailbox_wait_reduce(
    MailboxSlot* pinned_slot, float* gpu_latent_accum,
    int32_t num_tokens, int32_t latent_dim, cudaStream_t stream) {
    mailbox_wait_reduce_kernel<<<1, 256, 0, stream>>>(
        pinned_slot, gpu_latent_accum, num_tokens, latent_dim);
}

} // namespace cuda_ops
} // namespace huateng
