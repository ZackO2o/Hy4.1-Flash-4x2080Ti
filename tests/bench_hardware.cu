#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <thread>
#include <unistd.h>
#include <vector>

#include "huateng/adapter.hpp"
#include "huateng/config.hpp"
#include "huateng/engram.hpp"
#include "huateng/kernels_cpu.hpp"
#include "huateng/kernels_cuda.hpp"
#include "huateng/mailbox.hpp"
#include "huateng/memory_tier.hpp"
#include "huateng/tokenizer.hpp"

using namespace huateng;

namespace {

inline uint16_t fp32_to_fp16_bits(float f) {
    half h = __float2half(f);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

// Packs row-major [N, K] FP32 weights into HuaTeng lane-strided INT4_G128 format
void quantize_to_huateng_int4_g128(
    const float* W_fp32, int32_t N, int32_t K,
    std::vector<uint32_t>& out_packed, std::vector<uint16_t>& out_scales_fp16) {
    const int32_t num_groups = K / 128;
    const int32_t words_per_row = K / 8;
    out_packed.assign(static_cast<size_t>(N) * words_per_row, 0);
    out_scales_fp16.assign(static_cast<size_t>(N) * num_groups, 0);

    for (int32_t r = 0; r < N; ++r) {
        for (int32_t g = 0; g < num_groups; ++g) {
            const float* src = W_fp32 + static_cast<size_t>(r) * K + g * 128;
            float max_abs = 1e-8f;
            for (int i = 0; i < 128; ++i) {
                float a = std::fabs(src[i]);
                if (a > max_abs) max_abs = a;
            }
            float scale = max_abs / 7.0f;
            out_scales_fp16[static_cast<size_t>(r) * num_groups + g] = fp32_to_fp16_bits(scale);
            float inv_scale = 1.0f / scale;

            uint32_t* dst = out_packed.data() + static_cast<size_t>(r) * words_per_row + g * 16;
            for (int j = 0; j < 16; ++j) {
                uint32_t word = 0;
                for (int n = 0; n < 8; ++n) {
                    float v = src[n * 16 + j] * inv_scale;
                    int q = static_cast<int>(std::lrintf(v));
                    if (q < -8) q = -8;
                    if (q > 7)  q = 7;
                    word |= (static_cast<uint32_t>(q + 8) & 0xFu) << (n * 4);
                }
                dst[j] = word;
            }
        }
    }
}

void test_int4_parity_and_gpu_speed() {
    std::printf("\n[1/4] Testing SM75 CUDA vs AVX-512 INT4_G128 Parity & 4-GPU Bandwidth...\n");
    constexpr int32_t D = 1536;
    constexpr int32_t I = 1536;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> Wg_f(I * D), Wu_f(I * D), Wd_f(D * I), x_f(D);
    for (auto& v : Wg_f) v = dist(rng);
    for (auto& v : Wu_f) v = dist(rng);
    for (auto& v : Wd_f) v = dist(rng);
    for (auto& v : x_f)  v = dist(rng);

    std::vector<uint32_t> Wg_q, Wu_q, Wd_q;
    std::vector<uint16_t> Sg_h, Su_h, Sd_h;
    quantize_to_huateng_int4_g128(Wg_f.data(), I, D, Wg_q, Sg_h);
    quantize_to_huateng_int4_g128(Wu_f.data(), I, D, Wu_q, Su_h);
    quantize_to_huateng_int4_g128(Wd_f.data(), D, I, Wd_q, Sd_h);

    // CPU AVX-512 reference
    std::vector<float> y_cpu(D, 0.0f);
    cpu_ops::avx512_latent_expert_int4_g128(
        Wg_q.data(), Sg_h.data(), Wu_q.data(), Su_h.data(), Wd_q.data(), Sd_h.data(),
        x_f.data(), y_cpu.data(), D, I, 0.75f, 10.0f, 0, D);

    int dev_count = 0;
    cudaGetDeviceCount(&dev_count);
    std::printf("  Detected %d CUDA device(s)\n", dev_count);

    for (int g = 0; g < dev_count; ++g) {
        cudaSetDevice(g);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, g);

        uint32_t *d_Wg, *d_Wu, *d_Wd;
        half *d_Sg, *d_Su, *d_Sd, *d_x, *d_mid;
        float *d_y;

        cudaMalloc(&d_Wg, Wg_q.size() * 4);
        cudaMalloc(&d_Wu, Wu_q.size() * 4);
        cudaMalloc(&d_Wd, Wd_q.size() * 4);
        cudaMalloc(&d_Sg, Sg_h.size() * 2);
        cudaMalloc(&d_Su, Su_h.size() * 2);
        cudaMalloc(&d_Sd, Sd_h.size() * 2);
        cudaMalloc(&d_x, D * sizeof(half));
        cudaMalloc(&d_mid, I * sizeof(half));
        cudaMalloc(&d_y, D * sizeof(float));

        std::vector<half> x_h(D);
        for (int i = 0; i < D; ++i) x_h[i] = __float2half(x_f[i]);

        cudaMemcpy(d_Wg, Wg_q.data(), Wg_q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_Wu, Wu_q.data(), Wu_q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_Wd, Wd_q.data(), Wd_q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_Sg, Sg_h.data(), Sg_h.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_Su, Su_h.data(), Su_h.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_Sd, Sd_h.data(), Sd_h.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x_h.data(), D * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemset(d_y, 0, D * sizeof(float));

        cuda_ops::launch_sm75_latent_expert_int4(
            d_Wg, d_Sg, d_Wu, d_Su, d_Wd, d_Sd, d_x, d_mid, d_y, D, I, 0.75f, 10.0f, 0);
        cudaDeviceSynchronize();

        std::vector<float> y_gpu(D);
        cudaMemcpy(y_gpu.data(), d_y, D * sizeof(float), cudaMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (int i = 0; i < D; ++i) {
            float err = std::fabs(y_gpu[i] - y_cpu[i]);
            if (err > max_err) max_err = err;
        }

        // Benchmark: run 16 experts * 20 iterations (= 320 expert executions)
        constexpr int kIters = 320;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
        for (int it = 0; it < kIters; ++it) {
            cuda_ops::launch_sm75_latent_expert_int4(
                d_Wg, d_Sg, d_Wu, d_Su, d_Wd, d_Sd, d_x, d_mid, d_y, D, I, 0.75f, 10.0f, 0);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);

        double bytes_per_expert = static_cast<double>(Wg_q.size() * 4 * 3 + Sg_h.size() * 2 * 3);
        double gbps = (bytes_per_expert * kIters) / (ms * 1e6);
        std::printf("  GPU %d (%s, SM%d%d, %.1f GiB, NUMA %d): Parity max_err=%.6f | %.2f us/expert | Eff BW: %.1f GB/s\n",
                    g, prop.name, prop.major, prop.minor,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    TieredMemoryManager::detect_gpu_numa_node(g),
                    max_err, (ms * 1000.0) / kIters, gbps);

        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_Wg); cudaFree(d_Wu); cudaFree(d_Wd);
        cudaFree(d_Sg); cudaFree(d_Su); cudaFree(d_Sd);
        cudaFree(d_x); cudaFree(d_mid); cudaFree(d_y);
    }
}

void test_dual_socket_avx512_bandwidth() {
    std::printf("\n[2/4] Benchmarking Dual-Xeon AVX-512 NUMA Cold-Expert Bandwidth (INT4 & BF16)...\n");
    TieredMemoryManager mem;
    constexpr int32_t K = 1536;
    constexpr int32_t N_EXPERTS = 64; // 64 experts = ~235 MB INT4 / ~905 MB BF16 per NUMA node
    constexpr int32_t ROWS_TOTAL = N_EXPERTS * 1536;

    std::vector<float> x(K, 0.1f);

    for (int node = 0; node < 2; ++node) {
        size_t int4_bytes = static_cast<size_t>(ROWS_TOTAL) * (K / 8) * sizeof(uint32_t);
        size_t scale_bytes = static_cast<size_t>(ROWS_TOTAL) * (K / 128) * sizeof(uint16_t);
        size_t bf16_bytes = static_cast<size_t>(ROWS_TOTAL) * K * sizeof(uint16_t);

        auto* w_int4 = static_cast<uint32_t*>(mem.alloc_numa_ram(int4_bytes, node));
        auto* s_fp16 = static_cast<uint16_t*>(mem.alloc_numa_ram(scale_bytes, node));
        auto* w_bf16 = static_cast<uint16_t*>(mem.alloc_numa_ram(bf16_bytes, node));
        std::vector<float> y(ROWS_TOTAL, 0.0f);

        constexpr int kThreads = 18;
        auto run_bench = [&](bool is_bf16) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> ths;
            for (int t = 0; t < kThreads; ++t) {
                int r0 = (ROWS_TOTAL * t) / kThreads;
                int r1 = (ROWS_TOTAL * (t + 1)) / kThreads;
                ths.emplace_back([&, t, r0, r1, node]() {
                    cpu_set_t cs;
                    CPU_ZERO(&cs);
                    CPU_SET(node * 18 + t, &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                    if (is_bf16) {
                        cpu_ops::avx512_gemv_bf16_rows(w_bf16, x.data(), y.data(), K, r0, r1);
                    } else {
                        cpu_ops::avx512_gemv_int4_g128_rows(w_int4, s_fp16, x.data(), y.data(), K, r0, r1);
                    }
                });
            }
            for (auto& th : ths) th.join();
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double gb = static_cast<double>(is_bf16 ? bf16_bytes : (int4_bytes + scale_bytes)) / 1e9;
            return gb / sec;
        };

        // Warmup + measure
        run_bench(false);
        double bw_int4 = run_bench(false);
        run_bench(true);
        double bw_bf16 = run_bench(true);
        std::printf("  NUMA Node %d (18 AVX-512 cores): INT4_G128=%.1f GB/s | Native BF16=%.1f GB/s\n",
                    node, bw_int4, bw_bf16);
    }
}

void test_mailbox_gpu_cpu_overlap() {
    std::printf("\n[3/4] Testing Lock-Free GPU<->CPU Zero-Copy Mailbox Round-Trip Latency...\n");
    TieredMemoryManager mem;
    int numa = TieredMemoryManager::detect_gpu_numa_node(0);
    auto* slot = static_cast<MailboxSlot*>(mem.alloc_pinned_zero_copy(sizeof(MailboxSlot), numa));

    // Allocate 1 dummy INT4 expert on NUMA RAM
    constexpr int32_t D = 1536;
    size_t w_bytes = static_cast<size_t>(D) * (D / 8) * 4;
    size_t s_bytes = static_cast<size_t>(D) * (D / 128) * 2;
    auto* Wg = static_cast<uint32_t*>(mem.alloc_numa_ram(w_bytes, numa));
    auto* Sg = static_cast<uint16_t*>(mem.alloc_numa_ram(s_bytes, numa));

    cpu_ops::NumaWorkerPool pool;
    pool.start(numa, 18, slot, [&](int32_t /*layer*/, int32_t /*eid*/, const float* xin,
                                   float* yout, float rw, int32_t tid, int32_t nthreads) {
        int r0 = (D * tid) / nthreads;
        int r1 = (D * (tid + 1)) / nthreads;
        cpu_ops::avx512_latent_expert_int4_g128(
            Wg, Sg, Wg, Sg, Wg, Sg, xin, yout, D, D, rw, 10.0f, r0, r1);
    });

    cudaSetDevice(0);
    half* d_x; int32_t* d_ids; float* d_w; float* d_acc;
    cudaMalloc(&d_x, D * sizeof(half));
    cudaMalloc(&d_ids, 4 * sizeof(int32_t));
    cudaMalloc(&d_w, 4 * sizeof(float));
    cudaMalloc(&d_acc, D * sizeof(float));
    cudaMemset(d_x, 0, D * sizeof(half));
    cudaMemset(d_ids, 0, 4 * sizeof(int32_t));
    cudaMemset(d_w, 0, 4 * sizeof(float));
    cudaMemset(d_acc, 0, D * sizeof(float));

    // Test 20 round trips of 1 cold LatentMoE expert dispatched & waited inside CUDA stream!
    constexpr int kTrips = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kTrips; ++i) {
        cuda_ops::launch_mailbox_dispatch(slot, d_x, d_ids, d_w, 1, 1, 1, D, 0);
        cuda_ops::launch_mailbox_wait_reduce(slot, d_acc, 1, D, 0);
    }
    cudaDeviceSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kTrips;
    std::printf("  Lock-Free Mailbox (GPU0 -> 18-core AVX-512 cold expert -> GPU0 reduce): %.1f us/trip (completed=%llu)\n",
                avg_us, static_cast<unsigned long long>(pool.tasks_completed()));

    pool.stop();
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_acc);
}

void test_engram_uring_latency() {
    std::printf("\n[4/4] Benchmarking Linux io_uring O_DIRECT 16-Head Engram Random Reads...\n");
    const std::string tmp_path = "/tmp/huateng_engram_bench.bin";
    int fd = open(tmp_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) {
        std::printf("  [SKIP] Cannot create %s\n", tmp_path.c_str());
        return;
    }
    // Create 256 MiB test file
    if (fallocate(fd, 0, 0, 256LL * 1024 * 1024) != 0) {
        std::vector<char> mb(1024 * 1024, 0x5A);
        for (int i = 0; i < 256; ++i) {
            ssize_t wr = write(fd, mb.data(), mb.size());
            (void)wr;
        }
    }
    fsync(fd);
    close(fd);

    EngramStore store;
    auto cfg = Hy41Config::DefaultOfficial();
    Status st = store.init_nvme_uring(cfg, tmp_path, DType::BF16, 16ULL * 1024 * 1024, 64);
    if (!st) {
        std::printf("  [ERR] %s\n", st.message.c_str());
    } else {
        double avg_us = 0.0, p99_us = 0.0;
        st = store.benchmark_uring_random_reads(200, avg_us, p99_us);
        if (st) {
            std::printf("  16-Head Parallel 4KB O_DIRECT Engram Fetch: avg=%.1f us | p99=%.1f us\n",
                        avg_us, p99_us);
        } else {
            std::printf("  [ERR] %s\n", st.message.c_str());
        }
    }
    unlink(tmp_path.c_str());
}

void test_hotplug_lora_and_steering() {
    std::printf("\n[5/6] Testing Hot-Plug LoRA (r=32) & Steering Sidecar Parity, Speed, and VRAM Reclaim...\n");
    constexpr int32_t K = 3072;
    constexpr int32_t N = 1536;
    constexpr int32_t R = 32;
    constexpr float ALPHA = 64.0f;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> h_A(R * K), h_B(N * R), h_x(K), h_y0(N), h_steer(K);
    for (auto& v : h_A) v = dist(rng);
    for (auto& v : h_B) v = dist(rng);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_y0) v = dist(rng);
    for (auto& v : h_steer) v = dist(rng);

    // CPU golden reference for LoRA: y = y0 + (ALPHA/R) * B @ (A @ x)
    std::vector<float> tmp_r(R, 0.0f);
    for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += h_A[r * K + k] * h_x[k];
        tmp_r[r] = acc;
    }
    std::vector<float> y_ref = h_y0;
    const float sc = ALPHA / static_cast<float>(R);
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) acc += h_B[n * R + r] * tmp_r[r];
        y_ref[n] += sc * acc;
    }

    // CPU golden reference for Orthogonal Steering: h' = h - alpha * dot(h, v_hat) * v_hat
    std::vector<float> h_ref = h_x;
    double n2 = 0.0;
    for (float v : h_steer) n2 += static_cast<double>(v) * v;
    float inv_n = static_cast<float>(1.0 / std::sqrt(n2));
    double dot = 0.0;
    for (int k = 0; k < K; ++k) dot += static_cast<double>(h_ref[k]) * (h_steer[k] * inv_n);
    for (int k = 0; k < K; ++k) h_ref[k] -= static_cast<float>(dot) * (h_steer[k] * inv_n);

    cudaSetDevice(0);
    size_t vram_before = 0, vram_after_load = 0, vram_after_unload = 0, total_v = 0;
    cudaMemGetInfo(&vram_before, &total_v);

    AdapterManager mgr;
    auto st1 = mgr.load_synthetic_lora_for_test("test-r32", 30, LoraTarget::ROUTED_DOWN_PROJ,
                                                K, N, R, ALPHA, 0, h_A.data(), h_B.data());
    auto st2 = mgr.load_synthetic_steering_for_test("test-ortho", 30, K,
                                                    SteeringMode::ORTHOGONAL_PROJECT, 1.0f, 0, h_steer.data());
    cudaMemGetInfo(&vram_after_load, &total_v);

    auto sel = AdapterManager::parse_model_spec("Hy4.1-flash+lora:test-r32+steer:test-ortho");
    int32_t min_layer = 999;
    uint64_t kv_sig = mgr.compute_kv_signature(sel, &min_layer);

    half* d_x; float* d_y; float* d_r; float* d_h;
    cudaMalloc(&d_x, K * sizeof(half));
    cudaMalloc(&d_y, N * sizeof(float));
    cudaMalloc(&d_r, R * sizeof(float));
    cudaMalloc(&d_h, K * sizeof(float));

    std::vector<half> x_h(K);
    for (int k = 0; k < K; ++k) x_h[k] = __float2half(h_x[k]);
    cudaMemcpy(d_x, x_h.data(), K * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y0.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    mgr.apply_lora_hooks(sel, 30, LoraTarget::ROUTED_DOWN_PROJ, d_x, d_y, d_r, 0);
    mgr.apply_steering_hooks(sel, 30, d_h, K, 0);
    cudaDeviceSynchronize();

    std::vector<float> y_gpu(N), h_gpu(K);
    cudaMemcpy(y_gpu.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu.data(), d_h, K * sizeof(float), cudaMemcpyDeviceToHost);

    float max_lora_err = 0.0f, max_steer_err = 0.0f;
    for (int i = 0; i < N; ++i) max_lora_err = std::max(max_lora_err, std::fabs(y_gpu[i] - y_ref[i]));
    for (int i = 0; i < K; ++i) max_steer_err = std::max(max_steer_err, std::fabs(h_gpu[i] - h_ref[i]));

    // Benchmark LoRA + Steering overhead (500 calls)
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int it = 0; it < 500; ++it) {
        mgr.apply_lora_hooks(sel, 30, LoraTarget::ROUTED_DOWN_PROJ, d_x, d_y, d_r, 0);
        mgr.apply_steering_hooks(sel, 30, d_h, K, 0);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_r); cudaFree(d_h);
    mgr.unload_lora("test-r32");
    mgr.unload_steering("test-ortho");
    cudaMemGetInfo(&vram_after_unload, &total_v);

    std::printf("  LoRA r=32 Parity max_err=%.6f | Steering Ortho Parity max_err=%.6f\n",
                max_lora_err, max_steer_err);
    std::printf("  Combined LoRA+Steering Latency: %.2f us/layer | min_layer=%d (0-29 0-Copy KV!) | kv_sig=0x%llx\n",
                (ms * 1000.0) / 500.0, min_layer, static_cast<unsigned long long>(kv_sig));
    std::printf("  VRAM Reclaim on Unload: before=%.2f MiB -> loaded=%.2f MiB -> unloaded=%.2f MiB (load=%d,%d)\n",
                vram_before / (1024.0 * 1024.0), vram_after_load / (1024.0 * 1024.0),
                vram_after_unload / (1024.0 * 1024.0), st1.ok ? 1 : 0, st2.ok ? 1 : 0);
}

void test_real_hy41_tokenizer() {
    std::printf("\n[6/6] Testing Native C++20 BPE Tokenizer on ModelScope Hy4.1-flash tokenizer.json...\n");
    const std::string tok_path = "/data/models/Hy4.1-flash-INT4/tokenizer.json";
    BpeTokenizer tok;
    auto st = tok.load_from_json(tok_path);
    if (!st) {
        std::printf("  [INFO] %s (still downloading or not present yet)\n", st.message.c_str());
        return;
    }
    std::string prompt = "Hello HuaTeng! 你好，腾讯混元 Hy4.1-flash 推理引擎！";
    auto ids = tok.encode(prompt, false);
    std::string decoded = tok.decode(ids);
    std::printf("  Loaded vocab=%zu tokens | Input='%s'\n", tok.vocab_size(), prompt.c_str());
    std::printf("  Encoded (%zu tokens): [", ids.size());
    for (size_t i = 0; i < std::min<size_t>(ids.size(), 12); ++i) {
        std::printf("%d%s", ids[i], (i + 1 < std::min<size_t>(ids.size(), 12)) ? ", " : "");
    }
    std::printf("%s]\n", ids.size() > 12 ? ", ..." : "");
    std::printf("  Decoded='%s' | Exact match=%s\n", decoded.c_str(), (decoded == prompt) ? "PASS" : "DIFF");
}

} // namespace

int main() {
    std::printf("=================================================================\n");
    std::printf("  HuaTeng Engine — Hardware Verification & Microbenchmark Suite\n");
    std::printf("=================================================================\n");
    test_int4_parity_and_gpu_speed();
    test_dual_socket_avx512_bandwidth();
    test_mailbox_gpu_cpu_overlap();
    test_engram_uring_latency();
    test_hotplug_lora_and_steering();
    test_real_hy41_tokenizer();
    std::printf("\nAll HuaTeng Phase-1/2 hardware & adapter checks finished.\n");
    return 0;
}
