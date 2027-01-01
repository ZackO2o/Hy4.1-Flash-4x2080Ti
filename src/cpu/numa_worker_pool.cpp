#include "huateng/kernels_cpu.hpp"

#include <chrono>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <thread>

#ifdef HUATENG_HAS_NUMA
#include <numa.h>
#endif

namespace huateng {
namespace cpu_ops {

namespace {

std::vector<int32_t> get_numa_node_cores(int32_t numa_node) {
    std::vector<int32_t> cores;
#ifdef HUATENG_HAS_NUMA
    if (numa_available() >= 0) {
        bitmask* mask = numa_allocate_cpumask();
        if (numa_node_to_cpus(numa_node, mask) == 0) {
            int max_cpu = numa_num_configured_cpus();
            for (int c = 0; c < max_cpu; ++c) {
                if (numa_bitmask_isbitset(mask, c)) {
                    cores.push_back(c);
                }
            }
        }
        numa_free_cpumask(mask);
    }
#endif
    if (cores.empty()) {
        // Fallback for Dual-Xeon 8222L layout: Node 0 = 0..17, Node 1 = 18..35
        int base = (numa_node == 0) ? 0 : 18;
        for (int i = 0; i < 18; ++i) cores.push_back(base + i);
    }
    return cores;
}

void pin_current_thread_to_core(int32_t core_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
}

} // namespace

NumaWorkerPool::~NumaWorkerPool() {
    stop();
}

Status NumaWorkerPool::start(int32_t numa_node, int32_t num_threads,
                             MailboxSlot* slot, ColdExpertResolver resolver) {
    stop();
    if (!slot || !resolver || num_threads <= 0) {
        return Status::Error("Invalid NumaWorkerPool arguments");
    }
    numa_node_ = numa_node;
    slot_ = slot;
    resolver_ = std::move(resolver);
    stop_flag_.store(false, std::memory_order_release);
    active_epoch_.store(slot_->done_epoch, std::memory_order_release);
    workers_done_.store(0, std::memory_order_release);

    auto cores = get_numa_node_cores(numa_node);
    num_threads_ = std::min<int32_t>(num_threads, static_cast<int32_t>(cores.size()));
    threads_.reserve(num_threads_);
    for (int32_t t = 0; t < num_threads_; ++t) {
        threads_.emplace_back(&NumaWorkerPool::worker_loop, this, t, cores[t]);
    }
    return Status::OK();
}

void NumaWorkerPool::stop() {
    if (threads_.empty()) return;
    stop_flag_.store(true, std::memory_order_release);
    if (slot_) {
        slot_->cmd = static_cast<uint32_t>(MailboxCmd::SHUTDOWN);
        __atomic_store_n(&slot_->req_epoch, slot_->req_epoch + 1, __ATOMIC_RELEASE);
    }
    for (auto& th : threads_) {
        if (th.joinable()) th.join();
    }
    threads_.clear();
}

void NumaWorkerPool::worker_loop(int32_t tid, int32_t cpu_core) {
    pin_current_thread_to_core(cpu_core);
    uint64_t last_seen_epoch = __atomic_load_n(&slot_->done_epoch, __ATOMIC_ACQUIRE);

    while (!stop_flag_.load(std::memory_order_acquire)) {
        // Thread 0 polls GPU doorbell; all other threads wait on local L1 atomic active_epoch_
        uint64_t req = 0;
        if (tid == 0) {
            uint32_t spin = 0;
            while (!stop_flag_.load(std::memory_order_relaxed)) {
                req = __atomic_load_n(&slot_->req_epoch, __ATOMIC_ACQUIRE);
                if (req > last_seen_epoch) break;
                if (++spin < 4096) {
                    __builtin_ia32_pause();
                } else if (spin < 16384) {
                    std::this_thread::yield();
                } else if (spin < 32768) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            if (stop_flag_.load(std::memory_order_acquire) ||
                slot_->cmd == static_cast<uint32_t>(MailboxCmd::SHUTDOWN)) {
                active_epoch_.store(UINT64_MAX, std::memory_order_release);
                break;
            }
            // Zero output buffer once before fanning out tasks
            std::memset(slot_->latent_out, 0,
                        static_cast<size_t>(slot_->num_tokens) * HT_LATENT_DIM * sizeof(float));
            workers_done_.store(0, std::memory_order_relaxed);
            active_epoch_.store(req, std::memory_order_release);
        } else {
            uint32_t spin = 0;
            while (true) {
                req = active_epoch_.load(std::memory_order_acquire);
                if (req == UINT64_MAX || stop_flag_.load(std::memory_order_relaxed)) return;
                if (req > last_seen_epoch) break;
                if (++spin < 4096) {
                    __builtin_ia32_pause();
                } else if (spin < 16384) {
                    std::this_thread::yield();
                } else if (spin < 32768) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        // Partition cold experts across threads (zero atomic contention on output via local accum or row split)
        const int32_t ntasks = slot_->num_tasks;
        for (int32_t i = 0; i < ntasks; ++i) {
            const auto& task = slot_->tasks[i];
            const float* x_tok = slot_->latent_in + static_cast<size_t>(task.token_idx) * HT_LATENT_DIM;
            float* y_tok = slot_->latent_out + static_cast<size_t>(task.token_idx) * HT_LATENT_DIM;
            // Each worker computes its disjoint slice of output rows [row_begin, row_end) -> lock-free write!
            resolver_(slot_->layer_id, task.expert_id, x_tok, y_tok, task.router_weight, tid, num_threads_);
        }

        last_seen_epoch = req;
        int32_t done_cnt = workers_done_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (done_cnt == num_threads_) {
            auto t1 = std::chrono::steady_clock::now();
            slot_->cpu_cycles = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            completed_.fetch_add(1, std::memory_order_relaxed);
            // Ring CPU -> GPU completion doorbell!
            __atomic_store_n(&slot_->done_epoch, req, __ATOMIC_RELEASE);
        }
    }
}

} // namespace cpu_ops
} // namespace huateng
