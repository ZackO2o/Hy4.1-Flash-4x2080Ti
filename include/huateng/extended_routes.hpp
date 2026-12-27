#pragma once

#include <atomic>
#include <string>

#include "huateng/adapter.hpp"
#include "huateng/http_server.hpp"
#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/sampler.hpp"

namespace huateng {

// Builds the clean-room ExtraRouteHandler powering:
//   - POST /v1/messages & POST /v1/messages/count_tokens (Native Anthropic Messages API)
//   - POST /v1/responses, GET /v1/responses/{id}, DELETE /v1/responses/{id} (Stateful Responses API)
//   - POST /v1/nll (Exact 120,832-vocab FP64 NLL / PPL self-audit)
//   - POST /v1/state/fanout & /v1/swarm/fanout (Swarm CoW Fanout)
//   - POST /v1/context/analyze (Zero-GPU O(L) salience / noise / anchor analyzer)
//   - POST /v1/cache/pin, POST /v1/cache/unpin, GET /v1/cache/pins (Named TTL prefix pinning)
OpenAIServer::ExtraRouteHandler make_extended_route_handler(
    Hy41Tp4Runner& tp4,
    AdapterManager& adapters,
    const SamplingParams& default_sp,
    bool use_graph,
    bool use_spec,
    std::atomic<uint64_t>& total_requests,
    std::atomic<uint64_t>& total_prompt_tokens,
    std::atomic<uint64_t>& total_completion_tokens,
    std::atomic<uint64_t>& req_id_seq);

} // namespace huateng
