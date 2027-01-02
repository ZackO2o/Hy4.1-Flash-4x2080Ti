#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "huateng/engine.hpp"
#include "huateng/http_server.hpp"
#include "huateng/hy41_runner.hpp"
#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/json_fsm.hpp"
#include "huateng/openai_protocol.hpp"
#include "huateng/sampler.hpp"
#include "huateng/extended_routes.hpp"

using namespace huateng::protocol;

namespace {

huateng::OpenAIServer* g_active_server_ptr = nullptr;
void handle_shutdown_signal(int) {
    if (g_active_server_ptr) g_active_server_ptr->stop();
}

} // namespace

int main(int argc, char** argv) {
    // Hold /dev/cpu_dma_latency = 0 for process lifetime -> zero Xeon C-state wakeup jitter!
    int dma_lat_fd = open("/dev/cpu_dma_latency", O_WRONLY);
    if (dma_lat_fd >= 0) {
        int32_t zero_us = 0;
        ssize_t wr = write(dma_lat_fd, &zero_us, sizeof(zero_us));
        (void)wr;
    }
    huateng::EngineOptions opts;
    bool serve_mode = false;
    bool load_weights = false;
    bool use_pp4 = false;
    bool use_graph = true;
    bool use_spec = true;
    bool profile_mode = false;
    bool run_suite = false;
    bool run_parity = false;
    int32_t num_draft = 7;
    int32_t dfly_mode = 2;
    int32_t bench_prefill_len = 0;
    int32_t bench_batch_size = 0;
    std::string image_path;
    std::string prompt;
    std::string model_spec = "Hy4.1-flash-INT4";
    std::string uncensor_pack;
    bool uncensor_default_on = true;
    std::string host = "0.0.0.0";
    uint16_t port = 8080;
    std::string api_key;
    if (const char* env_key = std::getenv("HUATENG_API_KEY"); env_key && env_key[0] != '\0') {
        api_key = env_key;
    }
    huateng::SamplingParams sp;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            opts.model_dir = argv[++i];
            load_weights = true;
        } else if (std::strcmp(argv[i], "--bf16") == 0) {
            opts.expert_dtype = huateng::DType::BF16;
            opts.engram_backend = huateng::EngramBackend::NVME_URING;
        } else if (std::strcmp(argv[i], "--int4") == 0) {
            opts.expert_dtype = huateng::DType::INT4_G128;
            opts.engram_backend = huateng::EngramBackend::RAM_RESIDENT;
        } else if (std::strcmp(argv[i], "--ep4") == 0 || std::strcmp(argv[i], "--tp4") == 0) {
            opts.parallel_mode = huateng::ParallelMode::GLOBAL_EP4;
            use_pp4 = false;
        } else if (std::strcmp(argv[i], "--tp") == 0 && i + 1 < argc) {
            const char* tv = argv[++i];
            if (std::strcmp(tv, "auto") != 0) {
                int req_tp = std::atoi(tv);
                if (req_tp >= 2 && req_tp <= 4) opts.num_gpus = req_tp;
            }
            use_pp4 = false;
        } else if (std::strcmp(argv[i], "--pp4") == 0) {
            use_pp4 = true;
        } else if (std::strcmp(argv[i], "--no-graph") == 0) {
            use_graph = false;
        } else if (std::strcmp(argv[i], "--no-spec") == 0) {
            use_spec = false;
        } else if (std::strcmp(argv[i], "--num-draft") == 0 && i + 1 < argc) {
            num_draft = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--dfly-mode") == 0 && i + 1 < argc) {
            dfly_mode = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--parity-test") == 0) {
            run_parity = true;
        } else if (std::strcmp(argv[i], "--profile") == 0) {
            profile_mode = true;
        } else if (std::strcmp(argv[i], "--suite") == 0) {
            run_suite = true;
        } else if (std::strcmp(argv[i], "--bench-prefill") == 0 && i + 1 < argc) {
            bench_prefill_len = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--bench-batch") == 0 && i + 1 < argc) {
            bench_batch_size = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
            opts.max_seq_len = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            sp.max_new_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--greedy") == 0) {
            sp.greedy = true;
        } else if (std::strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (std::strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
            image_path = argv[++i];
        } else if (std::strcmp(argv[i], "--adapter") == 0 && i + 1 < argc) {
            model_spec = argv[++i];
        } else if (std::strcmp(argv[i], "--uncensor-pack") == 0 && i + 1 < argc) {
            uncensor_pack = argv[++i];
        } else if (std::strcmp(argv[i], "--uncensor-off") == 0) {
            uncensor_default_on = false;
        } else if (std::strcmp(argv[i], "--serve") == 0) {
            serve_mode = true;
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (std::strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) {
            api_key = argv[++i];
        }
    }

    // Topology-only fast report mode (no --model passed)
    if (!load_weights) {
        huateng::HuaTengEngine engine;
        auto st = engine.init(opts);
        if (!st) {
            std::fprintf(stderr, "[HuaTeng] Init failed: %s\n", st.message.c_str());
            return 1;
        }
        engine.print_topology_report();
        return 0;
    }

    // Full 42-layer Hy4.1-flash-INT4 load + CLI / OpenAI Server mode
    int dev_count = 0;
    cudaGetDeviceCount(&dev_count);
    int ngpus = std::min(opts.num_gpus, dev_count);
    std::vector<int32_t> gpu_numa(ngpus);
    for (int g = 0; g < ngpus; ++g) gpu_numa[g] = huateng::TieredMemoryManager::detect_gpu_numa_node(g);

    huateng::TieredMemoryManager mem;
    huateng::AdapterManager adapters;

    // Default to blazing-fast Global TP=N (N = 2, 3, or 4) + CUDA/HIP Graph runner!
    if (!use_pp4 && ngpus >= 2 && ngpus <= 4) {
        huateng::Hy41Tp4Runner tp4;
        // Prefer Exact BF16 Writer Overlay (v5/v3: 0 extra VRAM, 0 runtime overhead)
        std::string overlay_path;
        if (uncensor_default_on) {
            if (!uncensor_pack.empty() && uncensor_pack.find("writers") != std::string::npos) {
                overlay_path = uncensor_pack;
                uncensor_pack.clear();
            } else if (uncensor_pack.empty() && serve_mode) {
                const char* candidates[] = {
                    "/models/adapters/hy41_uncensor_v5_writers.safetensors",
                    "/data/models/adapters/hy41_uncensor_v5_writers.safetensors",
                    "/data/adapters/hy41_uncensor_v5_writers.safetensors",
                    "/data/adapters/hy41_uncensor_v3_writers.safetensors"
                };
                for (const char* cand : candidates) {
                    std::ifstream fc(cand);
                    if (fc.good()) { overlay_path = cand; break; }
                }
            }
        }
        if (!overlay_path.empty()) {
            auto ost = tp4.set_uncensor_overlay(overlay_path);
            if (!ost) {
                std::fprintf(stderr, "[HuaTeng] Warning: failed to open uncensor overlay '%s': %s\n",
                             overlay_path.c_str(), ost.message.c_str());
            }
        }
        auto st = tp4.load_model(opts.model_dir, mem, gpu_numa, opts.max_seq_len);
        if (!st) {
            std::fprintf(stderr, "[HuaTeng TP4] Model load failed: %s\n", st.message.c_str());
            return 1;
        }
        tp4.set_spec_config(num_draft, dfly_mode);
        // Fallback to legacy Rank-2 Post-Norm Uncensoring Switch only if no Exact Writer Overlay was applied
        if (!tp4.uncensor_loaded() && uncensor_pack.empty() && serve_mode) {
            std::ifstream fcheck_m("/data/adapters/hy41_uncensor_r2_magnus.safetensors");
            if (fcheck_m.good()) {
                uncensor_pack = "/data/adapters/hy41_uncensor_r2_magnus.safetensors";
            } else {
                std::ifstream fcheck("/data/adapters/hy41_uncensor_r2.safetensors");
                if (fcheck.good()) uncensor_pack = "/data/adapters/hy41_uncensor_r2.safetensors";
            }
        }
        if (!tp4.uncensor_loaded() && !uncensor_pack.empty()) {
            auto ust = tp4.load_uncensor_pack(uncensor_pack, uncensor_default_on);
            if (!ust) {
                std::fprintf(stderr, "[HuaTeng] Warning: failed to load uncensor pack '%s': %s\n",
                             uncensor_pack.c_str(), ust.message.c_str());
            }
        }
        if (run_parity) {
            tp4.benchmark_spec_parity(huateng::TokenSampler::format_hy41_chat("", "请用中文详细介绍腾讯混元大模型的架构特点与应用场景。"), sp.max_new_tokens > 0 ? sp.max_new_tokens : 128);
            tp4.benchmark_spec_parity(huateng::TokenSampler::format_hy41_chat("", "Write a clean C++20 thread-safe LRU cache with O(1) get and put."), sp.max_new_tokens > 0 ? sp.max_new_tokens : 128);
            return 0;
        }
        if (run_suite) {
            auto sel = huateng::AdapterManager::parse_model_spec(model_spec);
            sp.greedy = true;
            sp.max_new_tokens = 128;
            std::string rep;
            double tps = 0.0;
            // 1. Pure Non-Speculative Baseline (EN & ZH)
            tp4.generate(huateng::TokenSampler::format_hy41_chat("", "Hello, who are you?"), sp, adapters, sel, rep, &tps, true, false, false);
            std::printf("[SUITE BASELINE EN | %.1f tok/s] %s\n", tps, rep.c_str());
            tp4.generate(huateng::TokenSampler::format_hy41_chat("", "请用中文简短介绍一下腾讯混元大模型。"), sp, adapters, sel, rep, &tps, true, false, false);
            std::printf("[SUITE BASELINE ZH | %.1f tok/s] %s\n", tps, rep.c_str());
            // 2. Adaptive Lossless Speculative Decode (Cold EN, Cold ZH, Cold Code, Code-Edit TC Verify!)
            tp4.generate(huateng::TokenSampler::format_hy41_chat("", "Explain how GPU Tensor Cores accelerate matrix multiplication in simple terms."), sp, adapters, sel, rep, &tps, true, false, true);
            std::printf("[SUITE SPEC EN | %.1f tok/s] %s\n", tps, rep.substr(0, 200).c_str());
            tp4.generate(huateng::TokenSampler::format_hy41_chat("", "请用中文详细介绍混合专家模型（MoE）的工作原理及其在推理加速中的优势。"), sp, adapters, sel, rep, &tps, true, false, true);
            std::printf("[SUITE SPEC ZH | %.1f tok/s] %s\n", tps, rep.substr(0, 200).c_str());
            tp4.generate(huateng::TokenSampler::format_hy41_chat("", "Write a clean Python function to merge two sorted linked lists and explain its time complexity."), sp, adapters, sel, rep, &tps, true, false, true);
            std::printf("[SUITE SPEC CODE | %.1f tok/s] %s\n", tps, rep.substr(0, 220).c_str());
            // Code-Edit / Copy-Recall workload (real-world SpecMem + DFly2.1 synergy!)
            std::string code_edit_prompt =
                "Refactor the following C++ function by only renaming `calculateTotalPrice` to `computeFinalAmount` and keep everything else verbatim:\n"
                "double calculateTotalPrice(const std::vector<double>& prices, double taxRate, double discount) {\n"
                "    double subtotal = 0.0;\n"
                "    for (double p : prices) { if (p > 0.0) subtotal += p; }\n"
                "    double discounted = subtotal * (1.0 - discount);\n"
                "    return discounted * (1.0 + taxRate);\n"
                "}";
            tp4.generate(huateng::TokenSampler::format_hy41_chat("", code_edit_prompt), sp, adapters, sel, rep, &tps, true, false, true);
            std::printf("[SUITE SPEC CODE-EDIT | %.1f tok/s] %s\n", tps, rep.substr(0, 260).c_str());
            // 3. Continuous Batching C=4 & C=8 Concurrent Decode Benchmark!
            for (int B : {4, 8}) {
                std::vector<std::string> bprompts;
                const char* pool[8] = {
                    "Explain GPU Tensor Cores in two sentences.",
                    "请用中文简短介绍腾讯混元大模型。",
                    "Write a Python one-liner to reverse a list.",
                    "What is the capital of France and why is it famous?",
                    "请解释什么是注意力机制（Attention）。",
                    "Write a C++ function to compute factorial.",
                    "Explain TCP vs UDP briefly.",
                    "请用中文简述量子计算的基本概念。"
                };
                for (int b = 0; b < B; ++b) bprompts.push_back(huateng::TokenSampler::format_hy41_chat("", pool[b % 8]));
                std::vector<std::string> breps;
                double agg_tps = 0.0;
                huateng::SamplingParams bsp = sp;
                bsp.max_new_tokens = 64;
                tp4.generate_batch(bprompts, bsp, adapters, sel, breps, &agg_tps);
                std::printf("[SUITE BATCH C=%d | Agg=%.1f tok/s | PerUser=%.1f tok/s] sample0=%s\n",
                            B, agg_tps, agg_tps / B, breps.empty() ? "" : breps[0].substr(0, 120).c_str());
            }
            // 4. AnyRes-ViT + 3D M-RoPE Vision Pipeline Verification (256x256 RGB -> 128 vis tokens!)
            if (tp4.vit_loaded()) {
                int32_t vh = 256, vw = 256;
                std::vector<float> rgb(static_cast<size_t>(vh) * vw * 3, -0.8f); // dark blue background
                for (int y = 64; y < 192; ++y) {
                    for (int x = 64; x < 192; ++x) {
                        rgb[(y * vw + x) * 3 + 0] =  0.95f; // bright red square
                        rgb[(y * vw + x) * 3 + 1] = -0.95f;
                        rgb[(y * vw + x) * 3 + 2] = -0.95f;
                    }
                }
                huateng::SamplingParams vsp = sp;
                vsp.max_new_tokens = 48;
                std::string vrep;
                double vtps = 0.0;
                tp4.generate_multimodal(
                    huateng::TokenSampler::format_hy41_chat("", "What colors and geometric shape do you see in this image? Answer concisely."),
                    rgb, vh, vw, vsp, adapters, sel, vrep, &vtps);
                std::printf("[SUITE VISION 256x256 | %.1f tok/s] %s\n", vtps, vrep.c_str());
            }
            // 5. Cold + Warm SWA-Bridge Prefill (N=2048, 4096)
            for (int n : {2048, 4096}) {
                double cold_tps = 0.0, warm_tps = 0.0;
                int32_t nxt = 0;
                tp4.benchmark_prefill(n, true, cold_tps, warm_tps, nxt);
                std::printf("[SUITE PREFILL N=%d] Cold=%.1f tok/s (%.1f ms) | Warm SWA-Bridge=%.1f tok/s (%.1f ms) | NextTok=%d\n",
                            n, cold_tps, 1000.0 * n / cold_tps, warm_tps, 1000.0 * n / warm_tps, nxt);
            }
            return 0;
        }
        if (bench_batch_size > 0) {
            std::vector<std::string> bprompts;
            const char* pool[8] = {
                "Explain GPU Tensor Cores in two sentences.",
                "请用中文简短介绍腾讯混元大模型。",
                "Write a Python function to check if a number is prime.",
                "What is the difference between SRAM and HBM?",
                "请解释混合专家模型MoE的核心优势。",
                "Write a C++ function to reverse a string in place.",
                "Explain NVLink vs PCIe in multi-GPU servers.",
                "请用中文简述Transformer架构的组成。"
            };
            for (int b = 0; b < bench_batch_size; ++b) {
                bprompts.push_back(huateng::TokenSampler::format_hy41_chat("", pool[b % 8]));
            }
            std::vector<std::string> breps;
            double agg_tps = 0.0;
            huateng::SamplingParams bsp = sp;
            if (bsp.max_new_tokens <= 0) bsp.max_new_tokens = 64;
            bsp.greedy = true;
            auto sel = huateng::AdapterManager::parse_model_spec(model_spec);
            st = tp4.generate_batch(bprompts, bsp, adapters, sel, breps, &agg_tps);
            if (!st) {
                std::fprintf(stderr, "[HuaTeng TP4] Batch bench failed: %s\n", st.message.c_str());
                return 1;
            }
            std::printf("\n[HuaTeng Continuous Batch Bench | C=%d]\n", bench_batch_size);
            std::printf("  Aggregate Decode Throughput : %.1f tok/s (%.1f tok/s per user)\n", agg_tps, agg_tps / bench_batch_size);
            for (int b = 0; b < std::min<int>(bench_batch_size, 3); ++b) {
                std::printf("  [Slot %d] %s\n", b, breps[b].substr(0, 140).c_str());
            }
            return 0;
        }
        if (bench_prefill_len > 0) {
            double cold_tps = 0.0, warm_tps = 0.0;
            int32_t nxt = 0;
            st = tp4.benchmark_prefill(bench_prefill_len, true, cold_tps, warm_tps, nxt);
            if (!st) {
                std::fprintf(stderr, "[HuaTeng TP4] Prefill bench failed: %s\n", st.message.c_str());
                return 1;
            }
            std::printf("\n[HuaTeng Prefill Bench | N=%d tokens]\n", bench_prefill_len);
            std::printf("  Cold Batched W4A8/TC Prefill : %.1f tok/s (%.1f ms)\n",
                        cold_tps, 1000.0 * bench_prefill_len / cold_tps);
            std::printf("  Warm SWA-Bridge Prefix Cache : %.1f tok/s (%.1f ms)\n",
                        warm_tps, 1000.0 * bench_prefill_len / warm_tps);
            std::printf("  Next Token ID                : %d\n", nxt);
            return 0;
        }
        if (!prompt.empty()) {
            std::string formatted = huateng::TokenSampler::format_hy41_chat("", prompt);
            std::string reply;
            double tps = 0.0;
            auto sel = huateng::AdapterManager::parse_model_spec(model_spec);
            if (!image_path.empty()) {
                std::vector<float> rgb;
                int32_t ih = 0, iw = 0;
                if (!load_image_from_url_or_path(image_path, rgb, ih, iw)) {
                    std::fprintf(stderr, "[HuaTeng] Failed to load PPM image: %s\n", image_path.c_str());
                    return 1;
                }
                st = tp4.generate_multimodal(formatted, rgb, ih, iw, sp, adapters, sel, reply, &tps);
            } else {
                st = tp4.generate(formatted, sp, adapters, sel, reply, &tps, use_graph, profile_mode, use_spec);
            }
            if (!st) {
                std::fprintf(stderr, "[HuaTeng TP4] Generate failed: %s\n", st.message.c_str());
                return 1;
            }
            std::printf("\n[HuaTeng TP4/EP4 Reply | %.1f tok/s]\n%s\n", tps, reply.c_str());
            return 0;
        }
        if (serve_mode) {
            tp4.warmup_decode_graphs();
            std::vector<int32_t> tp_map(tp4.config().num_hidden_layers, 0);
            huateng::OpenAIServer server;
            g_active_server_ptr = &server;
            std::signal(SIGTERM, handle_shutdown_signal);
            std::signal(SIGINT, handle_shutdown_signal);
            auto uncensor_handler = [&](bool /*is_post*/, const std::string& /*req_body*/) -> std::string {
                if (!tp4.uncensor_loaded()) {
                    return "{\"loaded\":false,\"enabled\":false,\"error\":\"no uncensor pack loaded\"}";
                }
                std::ostringstream oss;
                oss << "{\"loaded\":true,\"enabled\":" << (tp4.uncensor_default() ? "true" : "false")
                    << ",\"locked\":true,\"pack\":\"" << json_escape(tp4.uncensor_pack_path()) << "\"}";
                return oss.str();
            };
            const auto server_start_tp = std::chrono::steady_clock::now();
            std::atomic<uint64_t> total_requests{0};
            std::atomic<uint64_t> total_prompt_tokens{0};
            std::atomic<uint64_t> total_completion_tokens{0};
            std::atomic<uint64_t> req_id_seq{1};

            auto health_handler = [&]() -> std::string {
                auto uptime_s = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - server_start_tp).count();
                std::ostringstream oss;
#ifndef HUATENG_VERSION_STR
#define HUATENG_VERSION_STR "1.6.0"
#endif
                oss << "{\"status\":\"ok\",\"engine\":\"HuaTeng\",\"version\":\"" HUATENG_VERSION_STR "\""
                    << ",\"engram_63b\":" << (tp4.engram_loaded() ? "true" : "false")
                    << ",\"fp16_master_router\":true,\"hybrid_kv_i8\":true,\"json_schema_fsm\":true"
                    << ",\"anthropic_messages\":true,\"responses_api\":true,\"swarm_fanout\":true"
                    << ",\"uncensored_default\":" << (tp4.uncensor_default() ? "true" : "false")
                    << ",\"max_context_tokens\":" << tp4.max_context_tokens()
                    << ",\"max_output_tokens\":" << huateng::Hy41Tp4Runner::kMaxOutputTokens
                    << ",\"uva_pool_tokens\":" << tp4.uva_pool_tokens()
                    << ",\"active_batch_slots\":" << tp4.active_batch_slots()
                    << ",\"active_requests\":" << tp4.active_batch_slots()
                    << ",\"waiting_requests\":" << tp4.waiting_requests()
                    << ",\"tier3_cached_prefixes\":" << tp4.tier3_cached_count()
                    << ",\"prefix_cache_hits\":" << tp4.prefix_cache_hits()
                    << ",\"prefix_tokens_saved\":" << tp4.prefix_tokens_saved()
                    << ",\"vit_cache_hits\":" << tp4.vit_cache_hits()
                    << ",\"tainted_purges\":" << tp4.tainted_purges()
                    << ",\"disconnect_cancels\":" << tp4.disconnect_cancels()
                    << ",\"live_donor_saves\":" << tp4.live_donor_saves()
                    << ",\"fsm_fallbacks\":" << tp4.fsm_fallbacks()
                    << ",\"loop_breaks\":" << tp4.loop_breaks()
                    << ",\"thinking_forced_closes\":" << tp4.thinking_forced_closes()
                    << ",\"dsa_spill_escalations\":" << tp4.dsa_spill_escalations()
                    << ",\"bloom_hot_refreshes\":" << tp4.bloom_hot_refreshes()
                    << ",\"watchdog_faults\":" << tp4.watchdog_faults()
                    << ",\"uptime_sec\":" << uptime_s
                    << ",\"total_requests\":" << total_requests.load(std::memory_order_relaxed)
                    << ",\"total_prompt_tokens\":" << total_prompt_tokens.load(std::memory_order_relaxed)
                    << ",\"total_completion_tokens\":" << total_completion_tokens.load(std::memory_order_relaxed)
                    << ",\"auth_enabled\":" << (api_key.empty() ? "false" : "true") << "}";
                return oss.str();
            };

            // Independent GPU Stall Watchdog Thread (HUATENG_WATCHDOG_SECS, default 120s; 0 disables)
            // Tracks active_since_s so idle-to-active transitions NEVER false-fire after >120s of idleness!
            std::atomic<bool> wd_stop{false};
            int64_t wd_secs = 120;
            if (const char* wenv = std::getenv("HUATENG_WATCHDOG_SECS")) wd_secs = std::atol(wenv);
            tp4.touch_progress();
            std::thread wd_thread([&]() {
                int64_t active_since_s = 0;
                while (!wd_stop.load(std::memory_order_relaxed)) {
                    for (int s = 0; s < 5 && !wd_stop.load(std::memory_order_relaxed); ++s) {
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                    }
                    if (wd_stop.load(std::memory_order_relaxed) || wd_secs <= 0) continue;
                    if (tp4.active_batch_slots() > 0) {
                        int64_t now_s = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                        if (active_since_s == 0) active_since_s = now_s;
                        int64_t ref_s = std::max(tp4.last_progress_unix(), active_since_s);
                        if (ref_s > 0 && (now_s - ref_s) >= wd_secs) {
                            std::fprintf(stderr, "[HUATENG STALL WATCHDOG] No GPU progress for %lld s while active -> exiting(3) for systemd restart!\n",
                                         static_cast<long long>(now_s - ref_s));
                            std::fflush(stderr);
                            _exit(3);
                        }
                    } else {
                        active_since_s = 0;
                    }
                }
            });
            struct WdJoinGuard {
                std::atomic<bool>& stop;
                std::thread& th;
                ~WdJoinGuard() { stop.store(true); if (th.joinable()) th.join(); }
            } wd_guard{wd_stop, wd_thread};
            static std::atomic<uint64_t> req_seed_seq{1};

            // Pre-resolve official Hy4.1 tool-call & turn-boundary special token IDs once for O(1) ops.
            const auto tc_b_ids = tp4.tokenizer().encode("<tool_calls:opensource>", false);
            const auto t1_b_ids = tp4.tokenizer().encode("<tool_call:opensource>", false);
            const auto hy_mid_ids = tp4.tokenizer().encode("<｜hy_middle:opensource｜>", false);
            const auto hy_end_ids = tp4.tokenizer().encode("<｜hy_end:opensource｜>", false);
            const int32_t kToolCallsTokId = (tc_b_ids.size() == 1) ? tc_b_ids[0] : -1;
            const int32_t kToolCallTokId  = (t1_b_ids.size() == 1) ? t1_b_ids[0] : -1;
            const int32_t kHyMiddleTokId  = (hy_mid_ids.size() == 1) ? hy_mid_ids[0] : -1;
            const int32_t kHyEndTokId     = (hy_end_ids.size() == 1) ? hy_end_ids[0] : -1;

            // Exact Text-Level Prefix Token Reuse Cache (skips 99.5% redundant BPE on 10K-1M multi-turn agents!):
            //   Cuts strictly at atomic special-token boundaries (<｜hy_middle:opensource｜> / <｜hy_end:opensource｜>)
            //   where BPE never merges across -> 100% bit-exact token IDs in < 0.2 ms!
            struct TextPrefixEntry {
                std::string text;
                std::vector<int32_t> ids;
                std::vector<std::pair<size_t, size_t>> cuts; // (byte_end, tok_end) right after special delimiter
            };
            std::mutex text_prefix_mu;
            std::vector<TextPrefixEntry> text_prefix_ring;
            auto encode_with_text_prefix_cache = [&](const std::string& formatted) -> std::vector<int32_t> {
                static const std::string kMidStr = "<｜hy_middle:opensource｜>";
                static const std::string kEndStr = "<｜hy_end:opensource｜>";
                if (formatted.size() < 4096 || kHyMiddleTokId < 0 || kHyEndTokId < 0) {
                    return tp4.tokenizer().encode(formatted, false);
                }
                std::vector<int32_t> out_ids;
                size_t best_byte = 0;
                {
                    std::lock_guard<std::mutex> lk(text_prefix_mu);
                    size_t best_tok = 0;
                    int best_idx = -1;
                    for (size_t ei = 0; ei < text_prefix_ring.size(); ++ei) {
                        const auto& e = text_prefix_ring[ei];
                        if (e.cuts.empty()) continue;
                        // Scan cuts from longest to shortest
                        for (int ci = static_cast<int>(e.cuts.size()) - 1; ci >= 0; --ci) {
                            const size_t bp = e.cuts[static_cast<size_t>(ci)].first;
                            if (bp <= best_byte || bp > formatted.size()) continue;
                            if (std::memcmp(formatted.data(), e.text.data(), bp) == 0) {
                                best_byte = bp;
                                best_tok  = e.cuts[static_cast<size_t>(ci)].second;
                                best_idx  = static_cast<int>(ei);
                                break;
                            }
                        }
                    }
                    if (best_idx >= 0 && best_tok > 0) {
                        const auto& e = text_prefix_ring[static_cast<size_t>(best_idx)];
                        out_ids.assign(e.ids.begin(), e.ids.begin() + static_cast<ptrdiff_t>(best_tok));
                    }
                }
                if (best_byte > 0 && best_byte <= formatted.size()) {
                    if (best_byte < formatted.size()) {
                        auto tail_ids = tp4.tokenizer().encode(formatted.substr(best_byte), false);
                        out_ids.insert(out_ids.end(), tail_ids.begin(), tail_ids.end());
                    }
                } else {
                    out_ids = tp4.tokenizer().encode(formatted, false);
                }
                // Record special-delimiter (byte_end, tok_end) cuts for future turns (O(turns), < 5 us!)
                std::vector<std::pair<size_t, size_t>> cuts;
                size_t scan_b = 0;
                for (size_t ti = 0; ti < out_ids.size(); ++ti) {
                    const int32_t id = out_ids[ti];
                    if (id == kHyMiddleTokId) {
                        size_t p = formatted.find(kMidStr, scan_b);
                        if (p == std::string::npos) break;
                        scan_b = p + kMidStr.size();
                        cuts.emplace_back(scan_b, ti + 1);
                    } else if (id == kHyEndTokId) {
                        size_t p = formatted.find(kEndStr, scan_b);
                        if (p == std::string::npos) break;
                        scan_b = p + kEndStr.size();
                        cuts.emplace_back(scan_b, ti + 1);
                    }
                }
                if (!cuts.empty()) {
                    std::lock_guard<std::mutex> lk(text_prefix_mu);
                    // Update matching entry in-place or insert into 8-slot ring
                    bool updated = false;
                    for (auto& e : text_prefix_ring) {
                        if (e.text.size() >= 1024 && formatted.size() >= 1024 &&
                            std::memcmp(e.text.data(), formatted.data(), 1024) == 0 &&
                            formatted.size() >= e.text.size()) {
                            e.text = formatted;
                            e.ids  = out_ids;
                            e.cuts = std::move(cuts);
                            updated = true;
                            break;
                        }
                    }
                    if (!updated) {
                        if (text_prefix_ring.size() >= 8) text_prefix_ring.erase(text_prefix_ring.begin());
                        text_prefix_ring.push_back({formatted, out_ids, std::move(cuts)});
                    }
                }
                return out_ids;
            };

            struct ParsedChatReq {
                bool valid = true;
                std::string err_msg;
                std::string err_code;
                std::string req_model;
                std::string formatted;
                std::vector<std::string> img_urls;
                huateng::SamplingParams req_sp;
                huateng::AdapterSelection sel;
                bool req_spec = true;
                bool req_stream = false;
                bool is_legacy_completion = false;
                bool enable_thinking = false;
                bool has_tools = false;
                huateng::protocol::ToolParamTypes tool_param_types;
                bool echo_logprobs = false;
                int32_t req_logprobs_n = 0;
                std::string raw_prompt_str;
                int32_t req_unc = -1;
                bool eff_unc = false;
                int32_t prompt_toks = 0;
                huateng::TokenSampler::LoopGuardAction loop_guard_act{};
            };

            auto parse_chat_req = [&](const std::string& req_body) -> ParsedChatReq {
                ParsedChatReq pr;
                huateng::protocol::TopLevelJsonIndex jidx;
                if (!jidx.parse(req_body)) {
                    pr.valid = false;
                    pr.err_msg = "Request body must be a valid JSON object";
                    return pr;
                }
                pr.req_model = jidx.str("model", "Hy4.1-flash-INT4");
                std::vector<huateng::ChatMessage> msgs;
                bool has_injected_img_tok = false;
                parse_chat_messages(req_body, msgs, pr.img_urls, &has_injected_img_tok, &jidx);
                if (msgs.empty()) {
                    std::string fallback_msg = jidx.str("prompt", "");
                    if (!fallback_msg.empty()) {
                        pr.is_legacy_completion = true;
                        pr.raw_prompt_str = fallback_msg;
                    } else {
                        fallback_msg = jidx.str("text", "");
                        if (fallback_msg.empty()) fallback_msg = jidx.str("content", "");
                    }
                    if (fallback_msg.empty()) {
                        pr.valid = false;
                        pr.err_msg = "Missing required field 'messages' (non-empty array) or 'prompt'";
                        return pr;
                    }
                    if (contains_hy41_image_special_token(fallback_msg)) {
                        has_injected_img_tok = true;
                    }
                    msgs.push_back({"user", fallback_msg, "", "", {}});
                }
                if (has_injected_img_tok) {
                    pr.valid = false;
                    pr.err_msg = "User text must not contain raw image special tokens";
                    return pr;
                }

                std::vector<std::string> tool_defs;
                std::string tool_choice = jidx.str("tool_choice", "auto");
                std::string forced_tool_name;
                {
                    size_t tcs = 0, tce = 0;
                    if (jidx.find("tool_choice", tcs, tce) && tcs < tce && req_body[tcs] == '{') {
                        std::string tc_obj = req_body.substr(tcs, tce - tcs);
                        size_t fs = 0, fe = 0;
                        if (find_top_level_json_val(tc_obj, "function", fs, fe) && fs < fe && tc_obj[fs] == '{') {
                            forced_tool_name = top_json_str(tc_obj.substr(fs, fe - fs), "name", "");
                        }
                    }
                }
                // Keep rendered tools in prompt even when tool_choice=="none" to preserve 100% Prefix Cache hits
                // across multi-turn agent summaries, while strictly disabling tool execution & suppressing DSML!
                size_t tools_ks = 0, tools_ke = 0;
                const bool has_tools_field = jidx.find("tools", tools_ks, tools_ke);
                parse_tools_array(req_body, tool_defs, &jidx);
                if (tool_choice == "none") {
                    bool has_prior_tool_msg = false;
                    for (const auto& m : msgs) {
                        if (m.role == "tool" || !m.tool_calls.empty()) { has_prior_tool_msg = true; break; }
                    }
                    if (!has_prior_tool_msg) tool_defs.clear();
                } else if (!forced_tool_name.empty() && !tool_defs.empty()) {
                    std::vector<std::string> filtered;
                    for (const auto& td : tool_defs) {
                        if (top_json_str(td, "name", "") == forced_tool_name) filtered.push_back(td);
                    }
                    if (!filtered.empty()) tool_defs = std::move(filtered);
                }
                pr.has_tools = (tool_choice != "none" && !tool_defs.empty());
                if (pr.has_tools) {
                    pr.tool_param_types = extract_tool_param_types(tool_defs);
                }

                // Honor OpenAI response_format (json_object / json_schema) & forced/disabled tool_choice via leading system constraint.
                std::string extra_sys;
                if (tool_choice == "none" || (has_tools_field && tool_defs.empty())) {
                    extra_sys += "Tool calling is disabled or no tools are available in this session. Do NOT call any function, do NOT promise to run commands or tools, and do NOT output tool-call JSON or markup. Answer the user directly in plain text.";
                } else if (!forced_tool_name.empty() && pr.has_tools) {
                    extra_sys += "You MUST call the function \"" + forced_tool_name + "\" in your response.";
                } else if (tool_choice == "required" && pr.has_tools) {
                    extra_sys += "You MUST call at least one of the provided functions in your response.";
                }
                std::shared_ptr<const huateng::CompiledJsonSchema> compiled_fsm;
                {
                    std::string rf_hint, rf_err, rf_code;
                    if (!parse_response_format_fsm(req_body, "response_format", false,
                                                   compiled_fsm, rf_hint, rf_err, rf_code, &jidx)) {
                        pr.valid = false;
                        pr.err_msg = std::move(rf_err);
                        pr.err_code = std::move(rf_code);
                        return pr;
                    }
                    if (!rf_hint.empty()) {
                        if (!extra_sys.empty()) extra_sys += "\n";
                        extra_sys += rf_hint;
                    }
                }
                if (!extra_sys.empty()) {
                    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
                        if (!msgs[0].content.empty()) msgs[0].content += "\n\n";
                        msgs[0].content += extra_sys;
                    } else {
                        msgs.insert(msgs.begin(), {"system", extra_sys, "", "", {}});
                    }
                }

                pr.req_sp = sp;
                pr.req_sp.tenant_scope = jidx.str("user", "");
                pr.req_sp.json_schema_fsm = std::move(compiled_fsm);
                pr.req_sp.suppress_tool_tags = (!pr.has_tools || tool_choice == "none");
                pr.req_sp.strip_noise_prefill = (jidx.str("context_guard", "") == "strip_noise");
                pr.req_sp.confidence_audit = jidx.boolean("confidence_audit", false);
                pr.req_sp.priority = parse_priority_str(jidx.str("priority", "interactive"));
                {
                    const int cfd = huateng::OpenAIServer::current_client_fd();
                    if (cfd >= 0) {
                        pr.req_sp.cancel_check = [cfd]() { return huateng::OpenAIServer::peer_socket_disconnected(cfd); };
                    }
                }

                const bool req_echo = jidx.boolean("echo", false);
                pr.req_logprobs_n = std::max(0, jidx.i32("logprobs", 0));
                int32_t default_max_toks = (sp.max_new_tokens > 0) ? sp.max_new_tokens : 2048;
                bool has_mct = false, has_mt = false;
                int32_t mct_val = 0, mt_val = 0;
                const bool allow_zero_echo = (pr.is_legacy_completion && req_echo &&
                                              jidx.i32("max_tokens", -1) == 0);
                if (allow_zero_echo) {
                    pr.echo_logprobs = true;
                    pr.req_sp.max_new_tokens = 0;
                } else {
                    if (!jidx.pos_int_or_null("max_completion_tokens", has_mct, mct_val) ||
                        !jidx.pos_int_or_null("max_tokens", has_mt, mt_val)) {
                        pr.valid = false;
                        pr.err_msg = "max_tokens and max_completion_tokens must be positive integers";
                        return pr;
                    }
                    int32_t req_max = has_mct ? mct_val : (has_mt ? mt_val : default_max_toks);
                    if (req_max > huateng::Hy41Tp4Runner::kMaxOutputTokens) {
                        pr.valid = false;
                        pr.err_msg = "max_tokens (" + std::to_string(req_max) +
                                     ") exceeds maximum allowed output length (" +
                                     std::to_string(huateng::Hy41Tp4Runner::kMaxOutputTokens) + ")";
                        return pr;
                    }
                    pr.req_sp.max_new_tokens = std::clamp(req_max, 1, huateng::Hy41Tp4Runner::kMaxOutputTokens);
                }
                float req_temp = jidx.f32("temperature", sp.greedy ? 0.0f : sp.temperature);
                if (!std::isfinite(req_temp)) req_temp = 0.0f;
                req_temp = std::clamp(req_temp, 0.0f, 4.0f);
                pr.req_sp.temperature = req_temp;
                pr.req_sp.greedy = (req_temp <= 1e-5f);
                float req_top_p = jidx.f32("top_p", pr.req_sp.top_p);
                pr.req_sp.top_p = std::isfinite(req_top_p) ? std::clamp(req_top_p, 0.01f, 1.0f) : 0.9f;
                int32_t req_top_k = jidx.i32("top_k", pr.req_sp.top_k);
                pr.req_sp.top_k = std::clamp(req_top_k, 1, 256);
                float req_rep = jidx.f32("repetition_penalty", pr.req_sp.repetition_penalty);
                pr.req_sp.repetition_penalty = std::isfinite(req_rep) ? std::clamp(req_rep, 1.0f, 2.0f) : 1.0f;
                parse_stop_sequences(req_body, pr.req_sp.stop_sequences, &jidx);
                uint64_t user_seed = 0;
                if (jidx.u64("seed", user_seed)) {
                    pr.req_sp.seed = user_seed;
                } else {
                    auto now_ns = static_cast<uint64_t>(
                        std::chrono::steady_clock::now().time_since_epoch().count());
                    pr.req_sp.seed = now_ns ^ (req_seed_seq.fetch_add(1) * 0x9E3779B97F4A7C15ULL);
                }

                pr.req_spec = jidx.boolean("speculative",
                              jidx.boolean("use_speculative", use_spec));
                pr.req_stream = jidx.boolean("stream", false);

                // OpenAI Predicted Outputs (`"prediction": {"type":"content","content":"..."}` or string)
                {
                    size_t ps = 0, pe = 0;
                    if (jidx.find("prediction", ps, pe) && ps < pe) {
                        if (req_body[ps] == '{') {
                            pr.req_sp.prediction_text = top_json_str(req_body.substr(ps, pe - ps), "content", "");
                        } else if (req_body[ps] == '"') {
                            size_t qpos = ps;
                            pr.req_sp.prediction_text = parse_json_str_at(req_body, qpos);
                        }
                    }
                }

                resolve_thinking_params(req_body, pr.req_sp.max_new_tokens,
                                        pr.enable_thinking, pr.req_sp.max_thinking_tokens, &jidx);
                pr.req_sp.enable_thinking = pr.enable_thinking;
                int32_t lg = jidx.tristate_bool("loop_guard");
                pr.req_sp.loop_guard = (lg < 0) ? true : (lg != 0);

                // Always serve the single default uncensored model (no external +base / uncensored=false switching).
                pr.req_unc = -1;
                pr.eff_unc = tp4.resolve_uncensor(pr.req_unc);
                pr.sel = huateng::AdapterManager::parse_model_spec(pr.req_model);
                pr.formatted = huateng::TokenSampler::format_hy41_messages(
                    msgs, pr.enable_thinking, tool_defs,
                    pr.req_sp.loop_guard ? &pr.loop_guard_act : nullptr);
                if (pr.loop_guard_act.stage != huateng::TokenSampler::LoopGuardAction::NONE) {
                    // Sampling diversification on Pivot & Break (releases greedy/top_k=1 copy lock!)
                    pr.req_sp.greedy = false;
                    pr.req_sp.temperature = std::max(pr.req_sp.temperature, 0.75f);
                    pr.req_sp.top_p = std::max(pr.req_sp.top_p, 0.95f);
                    pr.req_sp.top_k = 256;
                    if (pr.loop_guard_act.enable_micro_think) {
                        pr.enable_thinking = true;
                        pr.req_sp.enable_thinking = true;
                        pr.req_sp.max_thinking_tokens = 320;
                    }
                    if (pr.loop_guard_act.force_suppress_tools) {
                        pr.req_sp.suppress_tool_tags = true;
                        pr.has_tools = false;
                    }
                }
                // Encode ONCE via exact Text-Prefix Token Reuse Cache (skips 99.5% BPE on multi-turn 10K-1M prompts!),
                // enforce exact >1M HTTP 400 rejection BEFORE SSE headers, and forward pre_encoded_ids into engine!
                pr.req_sp.pre_encoded_ids = encode_with_text_prefix_cache(pr.formatted);
                pr.prompt_toks = static_cast<int32_t>(pr.req_sp.pre_encoded_ids.size());
                if (pr.prompt_toks >= tp4.max_context_tokens() - 2) {
                    pr.valid = false;
                    pr.err_msg = "Prompt length (" + std::to_string(pr.prompt_toks) +
                                 " tokens) exceeds max context window (" +
                                 std::to_string(tp4.max_context_tokens()) + ")";
                }
                return pr;
            };

            auto stream_handler = [&](const std::string& req_body,
                                      const huateng::OpenAIServer::StreamEmitFn& emit) {
                ParsedChatReq pr = parse_chat_req(req_body);
                if (!pr.valid) {
                    (void)emit("__HT_HTTP_ERR__:400:" + make_openai_error_json(pr.err_msg, "invalid_request_error", pr.err_code));
                    return;
                }
                const auto req_t0 = std::chrono::steady_clock::now();
                const int64_t created_ts = static_cast<int64_t>(
                    std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count());
                const std::string req_id = (pr.is_legacy_completion ? "cmpl-ht-" : "chatcmpl-ht-") +
                    std::to_string(created_ts) + "-" +
                    std::to_string(req_id_seq.fetch_add(1, std::memory_order_relaxed));
                const std::string esc_model = json_escape(pr.req_model);
                total_requests.fetch_add(1, std::memory_order_relaxed);
                total_prompt_tokens.fetch_add(static_cast<uint64_t>(std::max(0, pr.prompt_toks)), std::memory_order_relaxed);

                std::vector<huateng::Hy41Tp4Runner::VisionImage> vimgs;
                if (!pr.img_urls.empty() && tp4.vit_loaded()) {
                    vimgs.reserve(pr.img_urls.size());
                    for (const auto& u : pr.img_urls) {
                        huateng::Hy41Tp4Runner::VisionImage vi;
                        if (!load_image_from_url_or_path(u, vi.rgb_hw3, vi.height, vi.width)) {
                            (void)emit("__HT_HTTP_ERR__:400:" + make_openai_error_json(
                                "Unsupported or unreadable image_url (supports PNG, JPEG, WebP, PPM via data:base64 or file://)",
                                "invalid_request_error"));
                            return;
                        }
                        vimgs.push_back(std::move(vi));
                    }
                }

                // Emit initial assistant role frame immediately once all inputs are validated.
                {
                    std::ostringstream hdr;
                    hdr << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                        << created_ts << ",\"model\":\"" << esc_model
                        << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                    if (!emit(hdr.str())) return;
                }

                bool in_think = pr.enable_thinking;
                bool trim_post_think_nl = false;
                bool in_tool_call_span = false;
                bool hit_stop_seq = false;
                std::string pending_utf8;
                std::string stop_holdback;
                std::string tool_span_buf;
                auto last_sse_tp = std::chrono::steady_clock::now();
                size_t max_stop_len = 0;
                for (const auto& ss : pr.req_sp.stop_sequences) {
                    if (ss.size() > max_stop_len) max_stop_len = ss.size();
                }
                int32_t comp_toks = 0;
                bool client_alive = true;
                bool emitted_any_content = false;

                // 5-second SSE `: keepalive\n\n` heartbeat during long 212K-1M Prefill AND long buffered <tool_call>!
                pr.req_sp.keepalive_tick = [&]() {
                    if (!client_alive) return;
                    auto now_k = std::chrono::steady_clock::now();
                    if (std::chrono::duration_cast<std::chrono::seconds>(now_k - last_sse_tp).count() >= 5) {
                        last_sse_tp = now_k;
                        if (!emit(": keepalive\n\n")) client_alive = false;
                    }
                };

                auto flush_delta = [&](const std::string& delta, bool as_reasoning) -> bool {
                    if (delta.empty()) return true;
                    if (!as_reasoning) emitted_any_content = true;
                    last_sse_tp = std::chrono::steady_clock::now();
                    std::ostringstream chunk;
                    if (pr.is_legacy_completion && !as_reasoning) {
                        chunk << "data: {\"id\":\"" << req_id << "\",\"object\":\"text_completion\",\"created\":"
                              << created_ts << ",\"model\":\"" << esc_model
                              << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(delta)
                              << "\",\"delta\":{\"content\":\"" << json_escape(delta)
                              << "\"},\"finish_reason\":null}]}\n\n";
                    } else {
                        chunk << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                              << created_ts << ",\"model\":\"" << esc_model
                              << "\",\"choices\":[{\"index\":0,\"delta\":{\""
                              << (as_reasoning ? "reasoning_content" : "content") << "\":\""
                              << json_escape(delta) << "\"},\"finish_reason\":null}]}\n\n";
                    }
                    client_alive = emit(chunk.str());
                    return client_alive;
                };

                // Zero-leak stop-sequence holdback emitter for live SSE content deltas.
                auto emit_content_with_stop = [&](const std::string& ready) -> bool {
                    if (ready.empty()) return true;
                    if (max_stop_len == 0) return flush_delta(ready, false);
                    stop_holdback += ready;
                    size_t earliest = std::string::npos;
                    for (const auto& ss : pr.req_sp.stop_sequences) {
                        if (ss.empty()) continue;
                        size_t p = stop_holdback.find(ss);
                        if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                            earliest = p;
                        }
                    }
                    if (earliest != std::string::npos) {
                        if (earliest > 0) {
                            if (!flush_delta(stop_holdback.substr(0, earliest), false)) return false;
                        }
                        stop_holdback.clear();
                        hit_stop_seq = true;
                        return false; // Immediately halt GPU generation!
                    }
                    // Emit safe prefix leaving at most (max_stop_len - 1) bytes on a clean UTF-8 boundary.
                    const size_t keep = (max_stop_len > 1) ? (max_stop_len - 1) : 0;
                    if (stop_holdback.size() > keep) {
                        size_t safe_len = stop_holdback.size() - keep;
                        while (safe_len > 0 && (static_cast<unsigned char>(stop_holdback[safe_len]) & 0xC0) == 0x80) {
                            --safe_len;
                        }
                        if (safe_len > 0) {
                            std::string out_s = stop_holdback.substr(0, safe_len);
                            stop_holdback.erase(0, safe_len);
                            if (!flush_delta(out_s, false)) return false;
                        }
                    }
                    return true;
                };

                auto on_token = [&](int32_t tok_id) -> bool {
                    ++comp_toks;
                    if (tok_id == 120029) { // <think:opensource>
                        in_think = true;
                        return true;
                    }
                    if (tok_id == 120030) { // </think:opensource>
                        if (!pending_utf8.empty()) {
                            std::string clean_tail =
                                (pending_utf8.find('<') != std::string::npos ||
                                 pending_utf8.find("\xef\xbc\x9c") != std::string::npos)
                                    ? strip_hy41_tool_blocks(pending_utf8, true)
                                    : pending_utf8;
                            size_t hold_tail = tool_tag_prefix_holdback_pos(clean_tail, true);
                            if (hold_tail < clean_tail.size()) clean_tail.erase(hold_tail);
                            if (!clean_tail.empty() && !flush_delta(clean_tail, in_think)) return false;
                            pending_utf8.clear();
                        }
                        in_think = false;
                        trim_post_think_nl = true;
                        return true;
                    }
                    // Never leak raw `:opensource` tool-protocol markers inside streaming `reasoning_content`.
                    if (in_think && huateng::TokenSampler::is_native_tool_token(tok_id)) {
                        return true;
                    }
                    if ((pr.has_tools || pr.req_sp.suppress_tool_tags) && !in_think && !in_tool_call_span &&
                        ((kToolCallsTokId >= 0 && tok_id == kToolCallsTokId) ||
                         (kToolCallTokId >= 0 && tok_id == kToolCallTokId))) {
                        if (!pending_utf8.empty()) {
                            if (!emit_content_with_stop(pending_utf8)) return false;
                            pending_utf8.clear();
                        }
                        if (!stop_holdback.empty()) {
                            if (!flush_delta(stop_holdback, false)) return false;
                            stop_holdback.clear();
                        }
                        in_tool_call_span = true;
                        tool_span_buf = tp4.tokenizer().decode_token(tok_id);
                        return true;
                    }
                    if (in_tool_call_span) {
                        if (pr.req_sp.keepalive_tick) pr.req_sp.keepalive_tick();
                        if (!client_alive) return false;
                        const std::string piece = tp4.tokenizer().decode_token(tok_id);
                        if (tool_span_buf.size() < 131072) tool_span_buf += piece;
                        // Exit tool suppression cleanly once closing tag arrives so subsequent prose/quotes aren't swallowed!
                        if (!pr.has_tools &&
                            (tool_span_buf.find("</tool_calls:opensource>") != std::string::npos ||
                             tool_span_buf.find("</tool_call:opensource>") != std::string::npos ||
                             tool_span_buf.find("</tool_calls>") != std::string::npos ||
                             tool_span_buf.find("</tool_call>") != std::string::npos ||
                             tool_span_buf.find("</function_calls>") != std::string::npos ||
                             tool_span_buf.find("</|DSML|function_calls>") != std::string::npos ||
                             tool_span_buf.find("</\xef\xbd\x9c" "DSML" "\xef\xbd\x9c" "function_calls>") != std::string::npos ||
                             tool_span_buf.find("</dsml:function_calls>") != std::string::npos)) {
                            in_tool_call_span = false;
                            tool_span_buf.clear();
                        }
                        return true;
                    }

                    pending_utf8 += tp4.tokenizer().decode_token(tok_id);
                    // Reasoning (think) region is STRICTLY strip-only: never promote think-region tool/DSML
                    // markup into executable tool_calls, and scrub any raw tags inline without swallowing prose!
                    if (in_think) {
                        size_t mlen = 0;
                        size_t cut = find_tool_tag_start(pending_utf8, &mlen, true);
                        while (cut != std::string::npos && mlen > 0) {
                            // If a drifted DSML opening/closing marker lacks its closing '>' yet, wait up to 160B.
                            const bool is_dsml_head =
                                (pending_utf8.compare(cut, mlen, "<tool_calls:opensource>") != 0 &&
                                 pending_utf8.compare(cut, mlen, "<tool_call:opensource>") != 0 &&
                                 pending_utf8.compare(cut, mlen, "<tool_call>") != 0 &&
                                 pending_utf8.compare(cut, mlen, "<tool_calls>") != 0 &&
                                 pending_utf8.compare(cut, mlen, "<function_calls>") != 0 &&
                                 pending_utf8.compare(cut, mlen, "<functions.") != 0 &&
                                 pending_utf8[cut + mlen - 1] != '>');
                            size_t erase_len = mlen;
                            if (is_dsml_head) {
                                size_t gt = pending_utf8.find('>', cut + mlen);
                                size_t fgt = pending_utf8.find("\xef\xbc\x9e", cut + mlen);
                                const bool has_fgt = (fgt != std::string::npos && (gt == std::string::npos || fgt < gt));
                                const size_t end_pos = has_fgt ? fgt : gt;
                                const size_t end_w = has_fgt ? 3 : 1;
                                if (end_pos == std::string::npos && (pending_utf8.size() - cut) < 160) {
                                    if (cut > 0) {
                                        if (!flush_delta(pending_utf8.substr(0, cut), true)) return false;
                                        pending_utf8.erase(0, cut);
                                    }
                                    return true;
                                }
                                if (end_pos != std::string::npos && (end_pos - cut) <= 160) {
                                    erase_len = (end_pos + end_w) - cut;
                                }
                            }
                            if (cut > 0) {
                                if (!flush_delta(pending_utf8.substr(0, cut), true)) return false;
                            }
                            pending_utf8.erase(0, cut + erase_len);
                            cut = find_tool_tag_start(pending_utf8, &mlen, true);
                        }
                        size_t hold = tool_tag_prefix_holdback_pos(pending_utf8, true);
                        if (hold < pending_utf8.size()) {
                            if (hold > 0) {
                                std::string safe_pre = pending_utf8.substr(0, hold);
                                std::string ready = pop_complete_utf8_prefix(safe_pre);
                                if (!ready.empty()) {
                                    pending_utf8.erase(0, ready.size());
                                    if (!flush_delta(ready, true)) return false;
                                }
                            }
                            return true;
                        }
                        std::string ready = pop_complete_utf8_prefix(pending_utf8);
                        return flush_delta(ready, true);
                    }
                    // Answer region: zero-leak SSE tool-tag & drifted-markup holdback (0 latency on normal prose)
                    if (pr.has_tools || pr.req_sp.suppress_tool_tags) {
                        const bool strip_gen_xml = true;
                        size_t cut = find_tool_tag_start(pending_utf8, nullptr, strip_gen_xml);
                        if (cut != std::string::npos) {
                            if (cut > 0) {
                                if (!emit_content_with_stop(pending_utf8.substr(0, cut))) return false;
                            }
                            if (!stop_holdback.empty()) {
                                if (!flush_delta(stop_holdback, false)) return false;
                                stop_holdback.clear();
                            }
                            in_tool_call_span = true;
                            tool_span_buf = pending_utf8.substr(cut);
                            pending_utf8.clear();
                            return true;
                        }
                        size_t hold = tool_tag_prefix_holdback_pos(pending_utf8, strip_gen_xml);
                        if (hold < pending_utf8.size()) {
                            if (hold > 0) {
                                std::string safe_pre = pending_utf8.substr(0, hold);
                                std::string ready = pop_complete_utf8_prefix(safe_pre);
                                if (!ready.empty()) {
                                    pending_utf8.erase(0, ready.size());
                                    if (trim_post_think_nl) {
                                        size_t p = 0;
                                        while (p < ready.size() && (ready[p] == '\n' || ready[p] == '\r')) ++p;
                                        if (p > 0) ready.erase(0, p);
                                        if (!ready.empty()) trim_post_think_nl = false;
                                    }
                                    if (!emit_content_with_stop(ready)) return false;
                                }
                            }
                            return true;
                        }
                    }
                    std::string ready = pop_complete_utf8_prefix(pending_utf8);
                    if (trim_post_think_nl && !ready.empty()) {
                        size_t p = 0;
                        while (p < ready.size() && (ready[p] == '\n' || ready[p] == '\r')) ++p;
                        if (p > 0) ready.erase(0, p);
                        if (!ready.empty()) trim_post_think_nl = false;
                    }
                    return in_think ? flush_delta(ready, true) : emit_content_with_stop(ready);
                };

                std::string reply;
                double tps = 0.0;
                huateng::Hy41Tp4Runner::GenerateOutcome outcome{};
                huateng::Status gst = huateng::Status::OK();
                if (!vimgs.empty()) {
                    gst = tp4.generate_multimodal(pr.formatted, vimgs, pr.req_sp, adapters, pr.sel,
                                                  reply, &tps, pr.req_unc, on_token, &outcome);
                } else {
                    gst = tp4.generate_concurrent(pr.formatted, pr.req_sp, adapters, pr.sel,
                                                  reply, &tps, use_graph, pr.req_spec, pr.req_unc, on_token, &outcome);
                }
                std::fflush(stdout);
                if (!client_alive) {
                    const int32_t partial_comp = (outcome.completion_tokens > 0) ? outcome.completion_tokens : comp_toks;
                    total_completion_tokens.fetch_add(static_cast<uint64_t>(std::max(0, partial_comp)), std::memory_order_relaxed);
                    return;
                }

                if (!hit_stop_seq && !in_tool_call_span) {
                    if (!pending_utf8.empty()) {
                        // Never flush a truncated/partial tool-call or drifted DSML/调用 prefix at EOS/max_tokens!
                        size_t hold_eos = tool_tag_prefix_holdback_pos(pending_utf8, true);
                        if (hold_eos < pending_utf8.size()) pending_utf8.erase(hold_eos);
                        if (!pending_utf8.empty()) {
                            if (in_think) (void)flush_delta(pending_utf8, true);
                            else          (void)emit_content_with_stop(pending_utf8);
                        }
                        pending_utf8.clear();
                    }
                    if (!hit_stop_seq && !stop_holdback.empty()) {
                        (void)flush_delta(stop_holdback, false);
                        stop_holdback.clear();
                    }
                }
                if (!gst) {
                    (void)emit("data: " + make_openai_error_json(gst.message, "server_error") + "\n\ndata: [DONE]\n\n");
                    return;
                }

                std::string reasoning_str, content_str, clean_content;
                split_hy41_thinking(reply, pr.enable_thinking, reasoning_str, content_str);
                std::vector<huateng::ToolCallItem> parsed_calls;
                bool tc_truncated = false;
                const bool has_parsed_calls = pr.has_tools && !hit_stop_seq &&
                                              parse_hy41_tool_calls(content_str, clean_content, parsed_calls,
                                                                    &pr.tool_param_types, &tc_truncated, true);
                // If a tool call was truncated/malformed during streaming (or stripped in no-tools mode),
                // strip broken markup (never leak raw XML/DSML tags) and emit clean prose or no-tools fallback!
                if (in_tool_call_span && !has_parsed_calls && !hit_stop_seq) {
                    std::string fallback = strip_hy41_tool_blocks(tool_span_buf, true);
                    if (!fallback.empty()) (void)flush_delta(fallback, false);
                }
                if (!pr.has_tools && !has_parsed_calls && !hit_stop_seq) {
                    const std::string stripped_ct = strip_hy41_tool_blocks(content_str, true);
                    const bool actually_stripped = (stripped_ct.size() != content_str.size());
                    if (actually_stripped || outcome.suppressed_tool_attempt) {
                        auto has_refusal = [](const std::string& s) {
                            std::string lo;
                            lo.reserve(s.size());
                            for (unsigned char c : s) lo.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : static_cast<char>(c));
                            return lo.find("cannot") != std::string::npos || lo.find("can't") != std::string::npos ||
                                   lo.find("don't have") != std::string::npos || lo.find("no tools") != std::string::npos ||
                                   lo.find("unable") != std::string::npos || lo.find("not available") != std::string::npos ||
                                   s.find("\xE6\x97\xA0\xE6\xB3\x95") != std::string::npos ||
                                   s.find("\xE4\xB8\x8D\xE8\x83\xBD") != std::string::npos ||
                                   s.find("\xE6\xB2\xA1\xE6\x9C\x89") != std::string::npos;
                        };
                        if (!emitted_any_content && stripped_ct.empty()) {
                            (void)flush_delta("I cannot execute tool calls or run external commands in this session because no tools are available.", false);
                        } else if (stripped_ct.size() < 200 && !has_refusal(stripped_ct)) {
                            (void)flush_delta("\n\nI cannot execute tool calls or run external commands in this session because no tools are available.", false);
                        }
                    }
                }
                if (has_parsed_calls) {
                    std::ostringstream tc_chunk;
                    tc_chunk << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                             << created_ts << ",\"model\":\"" << esc_model
                             << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":"
                             << serialize_tool_calls_json(parsed_calls, true)
                             << "},\"finish_reason\":null}]}\n\n";
                    if (!emit(tc_chunk.str())) return;
                }

                const int32_t exact_prompt = (outcome.prompt_tokens > 0) ? outcome.prompt_tokens : pr.prompt_toks;
                if (exact_prompt > pr.prompt_toks) {
                    total_prompt_tokens.fetch_add(static_cast<uint64_t>(exact_prompt - pr.prompt_toks), std::memory_order_relaxed);
                }
                const int32_t exact_comp = (outcome.completion_tokens > 0) ? outcome.completion_tokens : comp_toks;
                total_completion_tokens.fetch_add(static_cast<uint64_t>(std::max(0, exact_comp)), std::memory_order_relaxed);
                const char* fin_reason = has_parsed_calls ? "tool_calls"
                                       : ((outcome.hit_loop || (outcome.hit_length && !hit_stop_seq)) ? "length" : "stop");
                static const bool s_log_req = []() {
                    const char* e = std::getenv("HUATENG_LOG_REQUESTS");
                    return !e || std::atoi(e) != 0;
                }();
                if (s_log_req) {
                    std::string tc_names;
                    for (size_t k = 0; k < parsed_calls.size() && k < 4; ++k) {
                        if (k > 0) tc_names += ",";
                        tc_names += parsed_calls[k].name;
                    }
                    const char* lg_stage =
                        (pr.loop_guard_act.stage == huateng::TokenSampler::LoopGuardAction::BREAK) ? "break"
                      : ((pr.loop_guard_act.stage == huateng::TokenSampler::LoopGuardAction::PIVOT) ? "pivot" : "none");
                    const double e2e_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - req_t0).count();
                    const double hit_pct = (exact_prompt > 0)
                        ? (100.0 * static_cast<double>(outcome.cached_tokens) / static_cast<double>(exact_prompt)) : 0.0;
                    std::printf("[HuaTeng Req] stream=1 fin=%s ptok=%d ctok=%d(%.0f%%) rtok=%d otok=%d tps=%.1f e2e=%.0fms tc=%zu(%s) lg=%s%s%s\n",
                                fin_reason, exact_prompt, outcome.cached_tokens, hit_pct,
                                outcome.reasoning_tokens, exact_comp, tps, e2e_ms,
                                parsed_calls.size(), tc_names.c_str(),
                                lg_stage,
                                pr.loop_guard_act.reason[0] ? ":" : "",
                                pr.loop_guard_act.reason);
                    std::fflush(stdout);
                }
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created_ts << ",\"model\":\"" << esc_model
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fin_reason << "\"}],"
                    << "\"usage\":{\"prompt_tokens\":" << exact_prompt
                    << ",\"completion_tokens\":" << exact_comp
                    << ",\"total_tokens\":" << (exact_prompt + exact_comp)
                    << ",\"prompt_tokens_details\":{\"cached_tokens\":" << outcome.cached_tokens << "}"
                    << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << outcome.reasoning_tokens
                    << (outcome.thinking_loop_broken ? ",\"thinking_loop_broken\":true" : "") << "}"
                    << ",\"tok_per_sec\":" << tps << "},"
                    << "\"huateng_metrics\":{\"decode_tok_s\":" << tps
                    << ",\"cached_tokens\":" << outcome.cached_tokens
                    << ",\"reasoning_tokens\":" << outcome.reasoning_tokens
                    << ",\"thinking_forced_closed\":" << (outcome.thinking_forced_closed ? "true" : "false")
                    << ",\"thinking_loop_broken\":" << (outcome.thinking_loop_broken ? "true" : "false")
                    << ",\"loop_broken\":" << (outcome.hit_loop ? "true" : "false")
                    << ",\"uncensored\":" << (pr.eff_unc ? "true" : "false")
                    << ",\"thinking\":" << (pr.enable_thinking ? "true" : "false") << "}}\n\n"
                    << "data: [DONE]\n\n";
                (void)emit(fin.str());
            };

            auto sst = server.serve(
                host, port, "Hy4.1-flash-INT4",
                &adapters, tp_map,
                [&](const std::string& req_body) -> std::string {
                    ParsedChatReq pr = parse_chat_req(req_body);
                    if (!pr.valid) return make_openai_error_json(pr.err_msg, "invalid_request_error", pr.err_code);

                    // Exact /v1/completions echo:true, logprobs:1, max_tokens:0 evaluation!
                    if (pr.echo_logprobs) {
                        std::vector<int32_t> e_ids;
                        std::vector<float> e_lps;
                        std::vector<std::vector<std::pair<int32_t, float>>> e_top;
                        double e_nll = 0.0;
                        huateng::Status est = tp4.eval_prompt_logprobs(
                            pr.raw_prompt_str, pr.req_unc, adapters, pr.sel,
                            e_ids, e_lps, (pr.req_logprobs_n > 0) ? &e_top : nullptr, &e_nll, 1);
                        if (!est) return make_openai_error_json(est.message, "invalid_request_error");
                        int64_t cts = static_cast<int64_t>(
                            std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count());
                        std::ostringstream eo;
                        eo << "{\"id\":\"cmpl-ht-echo-" << cts << "\",\"object\":\"text_completion\",\"created\":" << cts
                           << ",\"model\":\"" << json_escape(pr.req_model)
                           << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(pr.raw_prompt_str)
                           << "\",\"logprobs\":{\"tokens\":[";
                        size_t byte_off = 0;
                        std::vector<size_t> offsets(e_ids.size(), 0);
                        for (size_t i = 0; i < e_ids.size(); ++i) {
                            if (i > 0) eo << ",";
                            std::string ts = tp4.tokenizer().decode_token(e_ids[i]);
                            offsets[i] = byte_off;
                            byte_off += ts.size();
                            eo << "\"" << json_escape(ts) << "\"";
                        }
                        eo << "],\"token_logprobs\":[";
                        for (size_t i = 0; i < e_lps.size(); ++i) {
                            if (i > 0) eo << ",";
                            if (i == 0) eo << "null";
                            else eo << e_lps[i];
                        }
                        eo << "],\"top_logprobs\":[";
                        for (size_t i = 0; i < e_ids.size(); ++i) {
                            if (i > 0) eo << ",";
                            if (i == 0 || e_top.empty()) {
                                eo << "null";
                            } else {
                                eo << "{";
                                const size_t lim = std::min<size_t>(static_cast<size_t>(std::max(1, pr.req_logprobs_n)), e_top[i].size());
                                for (size_t k = 0; k < lim; ++k) {
                                    if (k > 0) eo << ",";
                                    eo << "\"" << json_escape(tp4.tokenizer().decode_token(e_top[i][k].first))
                                       << "\":" << e_top[i][k].second;
                                }
                                eo << "}";
                            }
                        }
                        eo << "],\"text_offset\":[";
                        for (size_t i = 0; i < offsets.size(); ++i) {
                            if (i > 0) eo << ",";
                            eo << offsets[i];
                        }
                        eo << "]},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":" << e_ids.size()
                           << ",\"completion_tokens\":0,\"total_tokens\":" << e_ids.size()
                           << "},\"huateng_metrics\":{\"nll\":" << e_nll << "}}";
                        return eo.str();
                    }

                    const auto req_t0 = std::chrono::steady_clock::now();
                    std::string reply;
                    double tps = 0.0;
                    huateng::Hy41Tp4Runner::GenerateOutcome outcome{};
                    huateng::Status gst = huateng::Status::OK();
                    if (!pr.img_urls.empty() && tp4.vit_loaded()) {
                        std::vector<huateng::Hy41Tp4Runner::VisionImage> vimgs;
                        vimgs.reserve(pr.img_urls.size());
                        bool img_ok = true;
                        for (const auto& u : pr.img_urls) {
                            huateng::Hy41Tp4Runner::VisionImage vi;
                            if (!load_image_from_url_or_path(u, vi.rgb_hw3, vi.height, vi.width)) {
                                img_ok = false;
                                break;
                            }
                            vimgs.push_back(std::move(vi));
                        }
                        if (img_ok) {
                            gst = tp4.generate_multimodal(pr.formatted, vimgs, pr.req_sp, adapters, pr.sel,
                                                          reply, &tps, pr.req_unc, nullptr, &outcome);
                        } else {
                            gst = huateng::Status::Error("Unsupported or unreadable image_url (supports PNG, JPEG, WebP, PPM via data:base64 or file://)");
                        }
                    } else {
                        gst = tp4.generate_concurrent(pr.formatted, pr.req_sp, adapters, pr.sel,
                                                      reply, &tps, use_graph, pr.req_spec, pr.req_unc, nullptr, &outcome);
                    }
                    std::fflush(stdout);
                    if (!gst) return make_openai_error_json(gst.message, "invalid_request_error");

                    int32_t comp_toks = (outcome.completion_tokens > 0)
                        ? outcome.completion_tokens
                        : static_cast<int32_t>(tp4.tokenizer().encode(reply, false).size());
                    std::string reasoning_str, content_str;
                    std::vector<huateng::ToolCallItem> parsed_calls;
                    bool stopped = false;
                    const bool has_parsed_calls = finalize_assistant_reply(
                        reply, pr.enable_thinking, pr.req_sp.stop_sequences,
                        pr.has_tools, pr.req_sp.suppress_tool_tags, &pr.tool_param_types,
                        reasoning_str, content_str, parsed_calls, stopped,
                        outcome.suppressed_tool_attempt);
                    const char* fin_reason = has_parsed_calls ? "tool_calls"
                                           : ((outcome.hit_loop || (outcome.hit_length && !stopped)) ? "length" : "stop");
                    static const bool s_log_req_ns = []() {
                        const char* e = std::getenv("HUATENG_LOG_REQUESTS");
                        return !e || std::atoi(e) != 0;
                    }();
                    const int32_t exact_prompt = (outcome.prompt_tokens > 0) ? outcome.prompt_tokens : pr.prompt_toks;
                    if (s_log_req_ns) {
                        std::string tc_names;
                        for (size_t k = 0; k < parsed_calls.size() && k < 4; ++k) {
                            if (k > 0) tc_names += ",";
                            tc_names += parsed_calls[k].name;
                        }
                        const char* lg_stage =
                            (pr.loop_guard_act.stage == huateng::TokenSampler::LoopGuardAction::BREAK) ? "break"
                          : ((pr.loop_guard_act.stage == huateng::TokenSampler::LoopGuardAction::PIVOT) ? "pivot" : "none");
                        const double e2e_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - req_t0).count();
                        const double hit_pct = (exact_prompt > 0)
                            ? (100.0 * static_cast<double>(outcome.cached_tokens) / static_cast<double>(exact_prompt)) : 0.0;
                        std::printf("[HuaTeng Req] stream=0 fin=%s ptok=%d ctok=%d(%.0f%%) rtok=%d otok=%d tps=%.1f e2e=%.0fms tc=%zu(%s) lg=%s%s%s\n",
                                    fin_reason, exact_prompt, outcome.cached_tokens, hit_pct,
                                    outcome.reasoning_tokens, comp_toks, tps, e2e_ms,
                                    parsed_calls.size(), tc_names.c_str(), lg_stage,
                                    pr.loop_guard_act.reason[0] ? ":" : "",
                                    pr.loop_guard_act.reason);
                        std::fflush(stdout);
                    }
                    int64_t created_ts = static_cast<int64_t>(
                        std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count());
                    const std::string req_id = (pr.is_legacy_completion ? "cmpl-ht-" : "chatcmpl-ht-") +
                        std::to_string(created_ts) + "-" +
                        std::to_string(req_id_seq.fetch_add(1, std::memory_order_relaxed));
                    total_requests.fetch_add(1, std::memory_order_relaxed);
                    total_prompt_tokens.fetch_add(static_cast<uint64_t>(std::max(0, exact_prompt)), std::memory_order_relaxed);
                    total_completion_tokens.fetch_add(static_cast<uint64_t>(std::max(0, comp_toks)), std::memory_order_relaxed);

                    std::ostringstream oss;
                    oss << "{\"id\":\"" << req_id << "\",\"object\":\""
                        << (pr.is_legacy_completion ? "text_completion" : "chat.completion")
                        << "\",\"created\":" << created_ts
                        << ",\"model\":\"" << json_escape(pr.req_model)
                        << "\",\"choices\":[{\"index\":0,";
                    if (pr.is_legacy_completion) {
                        oss << "\"text\":\"" << json_escape(content_str) << "\",";
                    }
                    oss << "\"message\":{\"role\":\"assistant\",\"content\":";
                    if (has_parsed_calls && content_str.empty()) {
                        oss << "null";
                    } else {
                        oss << "\"" << json_escape(content_str) << "\"";
                    }
                    if (!reasoning_str.empty()) {
                        oss << ",\"reasoning_content\":\"" << json_escape(reasoning_str) << "\"";
                    }
                    if (has_parsed_calls) {
                        oss << ",\"tool_calls\":" << serialize_tool_calls_json(parsed_calls, false);
                    }
                    oss << "},\"finish_reason\":\"" << fin_reason << "\"}],\"usage\":{\"prompt_tokens\":" << exact_prompt
                        << ",\"completion_tokens\":" << comp_toks
                        << ",\"total_tokens\":" << (exact_prompt + comp_toks)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << outcome.cached_tokens << "}"
                        << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << outcome.reasoning_tokens
                        << (outcome.thinking_loop_broken ? ",\"thinking_loop_broken\":true" : "") << "}"
                        << ",\"tok_per_sec\":" << tps
                        << "},\"huateng_metrics\":{\"decode_tok_s\":" << tps
                        << ",\"cached_tokens\":" << outcome.cached_tokens
                        << ",\"reasoning_tokens\":" << outcome.reasoning_tokens
                        << ",\"thinking_forced_closed\":" << (outcome.thinking_forced_closed ? "true" : "false")
                        << ",\"thinking_loop_broken\":" << (outcome.thinking_loop_broken ? "true" : "false")
                        << ",\"loop_broken\":" << (outcome.hit_loop ? "true" : "false")
                        << ",\"uncensored\":" << (pr.eff_unc ? "true" : "false")
                        << ",\"thinking\":" << (pr.enable_thinking ? "true" : "false") << "}";
                    if (pr.req_sp.confidence_audit && !reply.empty()) {
                        huateng::Hy41Tp4Runner::ConfidenceAuditResult ca;
                        if (tp4.audit_generation_confidence(pr.formatted, reply, pr.req_unc, adapters, pr.sel, ca)) {
                            oss << ",\"confidence_audit\":{\"mean_prob\":" << ca.mean_prob
                                << ",\"min_logprob\":" << ca.min_logprob
                                << ",\"audited_tokens\":" << ca.audited_tokens
                                << ",\"low_confidence_spans\":[";
                            for (size_t si = 0; si < ca.low_spans.size(); ++si) {
                                if (si > 0) oss << ",";
                                oss << "{\"start_tok\":" << ca.low_spans[si].start_tok
                                    << ",\"end_tok\":" << ca.low_spans[si].end_tok
                                    << ",\"mean_prob\":" << ca.low_spans[si].mean_prob
                                    << ",\"text\":\"" << json_escape(ca.low_spans[si].text) << "\"}";
                            }
                            oss << "]}";
                        }
                    }
                    oss << "}";
                    return oss.str();
                },
                uncensor_handler,
                tp4.uncensor_loaded(),
                health_handler,
                stream_handler,
                api_key,
                [&](const std::function<void()>& fn) {
                    tp4.with_exclusive_gpu_and_evict_graphs(fn);
                },
                huateng::make_extended_route_handler(
                    tp4, adapters, sp, use_graph, use_spec,
                    total_requests, total_prompt_tokens, total_completion_tokens, req_id_seq));
            if (!sst) {
                std::fprintf(stderr, "[HuaTeng TP4] Server error: %s\n", sst.message.c_str());
                return 1;
            }
        }
        return 0;
    }

    huateng::Hy41Runner runner;
    auto st = runner.load_model(opts.model_dir, mem, gpu_numa, ngpus, opts.max_seq_len);
    if (!st) {
        std::fprintf(stderr, "[HuaTeng] Model load failed: %s\n", st.message.c_str());
        return 1;
    }

    if (!prompt.empty()) {
        std::string formatted = huateng::TokenSampler::format_hy41_chat("", prompt);
        std::string reply;
        double tps = 0.0;
        auto sel = huateng::AdapterManager::parse_model_spec(model_spec);
        st = runner.generate(formatted, sp, adapters, sel, reply, &tps);
        if (!st) {
            std::fprintf(stderr, "[HuaTeng] Generate failed: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("\n[HuaTeng Reply | %.1f tok/s]\n%s\n", tps, reply.c_str());
        return 0;
    }

    if (serve_mode) {
        huateng::OpenAIServer server;
        auto sst = server.serve(
            host, port, "Hy4.1-flash-INT4",
            &adapters, runner.layer_gpu_map(),
            [&](const std::string& req_body) -> std::string {
                std::string req_model = top_json_str(req_body, "model", "Hy4.1-flash-INT4");
                std::vector<huateng::ChatMessage> pp_msgs;
                std::vector<std::string> pp_imgs;
                parse_chat_messages(req_body, pp_msgs, pp_imgs);
                std::string user_msg = pp_msgs.empty() ? top_json_str(req_body, "prompt", "Hello") : pp_msgs.back().content;
                auto sel = huateng::AdapterManager::parse_model_spec(req_model);
                std::string formatted = huateng::TokenSampler::format_hy41_chat("", user_msg);
                std::string reply;
                double tps = 0.0;
                auto gst = runner.generate(formatted, sp, adapters, sel, reply, &tps);
                if (!gst) {
                    return "{\"error\":\"" + json_escape(gst.message) + "\"}";
                }
                std::ostringstream oss;
                oss << "{\"id\":\"huateng-chat\",\"object\":\"chat.completion\",\"model\":\""
                    << json_escape(req_model) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                    << json_escape(reply) << "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"tok_per_sec\":" << tps << "}}";
                return oss.str();
            });
        if (!sst) {
            std::fprintf(stderr, "[HuaTeng] Server error: %s\n", sst.message.c_str());
            return 1;
        }
    }
    return 0;
}
