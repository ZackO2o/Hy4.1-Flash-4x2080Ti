#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "huateng/adapter.hpp"
#include "huateng/types.hpp"

namespace huateng {

// Zero-dependency native C++20 POSIX HTTP/1.1 OpenAI-compatible server with Hot-Plug LoRA & Steering API
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   GET  /v1/uncensor
//   POST /v1/uncensor   ({"enabled": true|false})
//   POST /v1/chat/completions
//   POST /v1/adapters/lora/load
//   POST /v1/adapters/lora/unload
//   POST /v1/adapters/steering/load
//   POST /v1/adapters/steering/unload
class OpenAIServer {
public:
    using CompletionHandler = std::function<std::string(const std::string& request_body)>;
    // Emits one SSE frame (e.g. "data: {...}\n\n") over HTTP/1.1 chunked encoding.
    // Returns false if the client closed the connection so generation can abort immediately.
    using StreamEmitFn = std::function<bool(const std::string& sse_frame)>;
    using StreamCompletionHandler = std::function<void(const std::string& request_body, const StreamEmitFn& emit)>;
    using UncensorHandler     = std::function<std::string(bool is_post, const std::string& request_body)>;
    using HealthHandler       = std::function<std::string()>;
    using AdapterMutationHook = std::function<void(const std::function<void()>&)>;
    // Extensible route hook for /v1/messages, /v1/responses, /v1/nll, /v1/state/fanout, /v1/context/analyze, /v1/cache/*
    // Returns true if the route was handled; sets out_code & out_body (or streams via emit and sets out_streamed=true).
    using ExtraRouteHandler   = std::function<bool(const std::string& method, const std::string& path,
                                                   const std::string& body, const StreamEmitFn& emit,
                                                   int& out_code, std::string& out_body, bool& out_streamed)>;

    OpenAIServer() = default;
    ~OpenAIServer();

    // Non-blocking <250ms client TCP disconnect probe (works during long prefill, <think>, and non-streaming!)
    static bool peer_socket_disconnected(int fd);
    static int  current_client_fd();

    Status serve(const std::string& host, uint16_t port,
                 const std::string& model_name,
                 AdapterManager* adapters,
                 std::vector<int32_t> layer_to_gpu,
                 CompletionHandler handler,
                 UncensorHandler uncensor_handler = nullptr,
                 bool uncensor_available = false,
                 HealthHandler health_handler = nullptr,
                 StreamCompletionHandler stream_handler = nullptr,
                 const std::string& api_key = "",
                 AdapterMutationHook adapter_hook = nullptr,
                 ExtraRouteHandler extra_handler = nullptr);
    void stop();

private:
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
};

} // namespace huateng
