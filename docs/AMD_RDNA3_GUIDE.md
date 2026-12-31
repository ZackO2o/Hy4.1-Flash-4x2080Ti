# HuaTeng — AMD Radeon RX 7900 XTX (RDNA 3 `gfx1100`) Engineering & Multi-GPU Recipe Guide

> **Platform Distinction**: HuaTeng is a **single unified clean-room C++20 inference engine** supporting two distinct hardware tracks with **zero code duplication and zero cross-platform regression**:
> - **Flagship CUDA Track**: `4× NVIDIA RTX 2080 Ti 22GB` (`88 GiB VRAM`, Turing `SM75`, Dual NVLink2 Pairs) — see [README.md](../README.md) & [docs/ARCHITECTURE.md](./ARCHITECTURE.md).
> - **AMD ROCm Track (This Guide)**: `2× / 3× / 4× AMD Radeon RX 7900 XTX 24GB` (`48 / 72 / 96 GiB VRAM`, RDNA 3 `gfx1100`, ROCm 7.1, PCIe 4.0 x16).

<div align="center">
  <img src="./images/amd_vs_nvidia_benchmarks.png" alt="HuaTeng AMD RX 7900 XTX vs NVIDIA RTX 2080 Ti Measured Benchmarks" width="100%"/>
</div>

---

## 1. AMD Reference Hardware Configuration (Complete BOM)

Measured and verified on a dedicated single-socket EPYC PCIe 4.0 server (clearly distinct from the dual-socket Xeon + 4× RTX 2080 Ti CUDA host):

| Component | Exact AMD Testbed Specification | Engineering Notes & Topology Impact |
| :--- | :--- | :--- |
| **GPUs** | **3× AMD Radeon RX 7900 XTX 24GB** (`72 GiB VRAM` total; **Slot 4 open** for plug-and-play `4×` / `96 GiB`) | RDNA 3 `gfx1100` · Wave32 native (`WARP_SIZE=32`) · `960 GB/s` GDDR6/GPU · Hardware WMMA (`735 TOPS INT8` / `369 TFLOPS FP16`) |
| **PCIe Topology** | **3× Independent EPYC Root Complexes** (`00:01.1 → 03:00.0`, `80:01.1 → 83:00.0`, `c0:03.1 → c5:00.0`) | All cards verified at **PCIe 4.0 x16 (16 GT/s)** · **32 GiB Resizable BAR** enabled · `MaxReadReq 512` |
| **GPU Power / Clocks** | **All 3× unlocked to `350.0W`** (`GPU[2]` lifted from `257W` via sysfs `power1_cap_max`) · **`COMPUTE` profile (`#4`)** · DPM `high` · RunPM=`on` | `hw_tune_amd.sh` pins `FCLK=2301 MHz`, `MCLK=1249 MHz`, `SOCCLK=1500 MHz`, disables PCIe Runtime PM sleep |
| **CPU** | **1× AMD EPYC 7K62** (`48C / 96T`, Single NUMA Node 0, `AVX2 + FMA`) | Unified NUMA memory domain; clean AVX2+FMA port of Engram & SpecMem kernels |
| **System Memory** | **256 GB (`247 GiB` usable) 8-Channel ECC DDR4-2133** (`8× 32 GB`) | Hosts `118.2 GiB` 4-layer Engram + Mapped Pinned DDR4 MoE tier (`27.96 GB/s/GPU`, `76–83 GB/s` agg) + 1M UVA KV |
| **Storage** | **476.9 GB SATA III SSD** (`/dev/sda`) | `HUATENG_KEEP_PAGE_CACHE=1` keeps shards warm in 256 GB RAM for **`~25s` warm reloads** |
| **Software Stack** | **Ubuntu 24.04 LTS** · **ROCm `7.1.0`** (`hipcc` / Clang 20) · **CMake + Ninja** | Pure native C++20 + HIP + rocBLAS — zero Python, zero PyTorch, zero vLLM |

---

## 2. Three Turnkey Multi-GPU Recipes (`2× / 3× / 4× RX 7900 XTX`) — 41-Layer Global Expert-LRU

Because `Hy4.1-flash-INT4` requires **`~71.3 GiB` aggregate VRAM** for all 41 MoE layers (`594 MiB/layer` at TP=3, `891 MiB/layer` at TP=2) plus dense attention, vision, DFly2.1, and KV caches, HuaTeng introduces a **100% Lossless 41-Layer Global Expert-Level LRU Hot VRAM Cache** (`src/runtime/tp4_loader.cpp` + `tp4_decode.cpp`):
- Instead of placing `33` full layers in VRAM and leaving `8` tail layers at `0%` hit rate in Host DDR4, HuaTeng distributes the exact same VRAM budget uniformly across **all 41 layers** (`410/512 = 80.1%` on `--tp 3`; `249/512 = 48.6%` on `--tp 2`) pre-sorted by `e_score_correction_bias`.
- Kernels resolve expert addresses through a `164 KiB/GPU` L1-cached pointer table (`d_expert_ptrs_`, **zero HIP Graph re-captures**), record touched experts on rank 0 via zero-atomic 1-byte writes, and promote missed hot experts via OpenMP-parallel disjoint swaps with steady-state 2-hit admission (**~95%+ steady-state VRAM hit rate** on `--tp 3` while keeping `118.2 GiB` Engram **100% resident in DDR4 page cache**!).

<div align="center">
  <img src="./images/amd_rdna3_architecture.png" alt="HuaTeng AMD RDNA 3 Hardware Topology and 2/3/4-GPU Recipes" width="100%"/>
</div>

| Recipe | Command Flag | GPUs & Total VRAM | 41-Layer Expert-LRU VRAM / DDR4 Split | Free VRAM/GPU | Status | Best Use Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Recipe A (2-GPU)** | `--tp 2` | `2× RX 7900 XTX` (`48 GiB`) | **`249/512` VRAM/layer** (`48.6%`, `17.35 GiB/GPU`) + **`263/layer` DDR4** (`18.33 GiB/GPU`) | `1,000–1,098 MiB` | **Live Verified** | Dual-card workstation / budget 63.5B + Vision + 1M ctx |
| **Recipe B (3-GPU)** | `--tp 3` | `3× RX 7900 XTX` (`72 GiB`) | **`410/512` VRAM/layer** (`80.1%`, `19.05 GiB/GPU`) + **`102/layer` DDR4** (`4.74 GiB/GPU`) | `698–998 MiB` (`0 OOM`) | **Live Verified** | High-throughput daily coding/chat/multi-user server (`52–191 tok/s`, `2,469 PF`) |
| **Recipe C (4-GPU)** | `--tp 4` | `4× RX 7900 XTX` (`96 GiB`) | **`512/512` 100% VRAM** (`17.83 GiB/GPU`) + **`0` Host Spill** | `~2.5+ GiB` | **Plug & Play Ready** | Zero host-PCIe MoE latency; full-VRAM flagship AMD performance |

> **Non-Power-of-2 TP=3 Engineering**: `Hy4.1-flash` has `32` attention heads and `1,536` MoE intermediate width. For `--tp 3`, HuaTeng partitions `1,536 / 3 = 512` (`0%` MoE skew!) and balances attention heads `11 / 11 / 10` (`KV = 22 / 22 / 20`) with exact rank-aware offset mapping — verified **100% bit-exact** against `--tp 2` (`NextTok = 45813` at `N=2048` and `54403` at `N=4096`) with **0 register spills and 0 Wave64 kernels** across all compiled HIP kernels.

---

## 3. Side-by-Side Live Measured Benchmarks: NVIDIA 4× 2080 Ti vs AMD 2× / 3× / 4× 7900 XTX

All NVIDIA `4× 2080 Ti`, AMD `3× 7900 XTX`, and AMD `2× 7900 XTX` numbers below are **100% live measured** on identical `Tencent-Hunyuan/Hy4.1-flash-INT4` weights. `4× 7900 XTX` projections are explicitly marked as *Projected* based on eliminating the remaining host MoE overflow (`0` DDR4 expert reads).

| Benchmark Workload | NVIDIA `4× RTX 2080 Ti 22GB` (CUDA SM75 · 41/41 VRAM · NVLink2) | AMD `3× RX 7900 XTX 24GB` (ROCm 7.1 · **410/512 Expert-LRU** · PCIe 4.0) | AMD `2× RX 7900 XTX 24GB` (ROCm 7.1 · **249/512 Expert-LRU** · PCIe 4.0) | AMD `4× RX 7900 XTX 24GB` (ROCm 7.1 · 512/512 VRAM · *Projected*) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Decode (`M=1`, EN / ZH)** | `~65–72 tok/s` (no-spec) | **`49.3 / 52.1 tok/s`** | **`25.9 / 27.0 tok/s`** | *~80–95 tok/s* |
| **Speculative Prose (`ZH / EN`, `TVD=0`)** | **`129.4 / 112.2 tok/s`** | **`59.7 tok/s`** (ZH) / **`49.1 tok/s`** (EN) | **`33.9 tok/s`** (ZH) / **`28.5 tok/s`** (EN) | *~115 – 150+ tok/s* |
| **Speculative Code Generation (`T=0.0`)** | **`169.3 tok/s`** | **`68.4 tok/s`** | **`31.9 tok/s`** | *~150 – 190+ tok/s* |
| **Speculative Code Refactor / Edit** | **`305.0 tok/s`** | **`163.8 tok/s`** (`6.07 tok/step`) | **`73.2 tok/s`** (`4.94 tok/step`) | *~280 – 340+ tok/s* |
| **Continuous Batching `C=4` (Aggregate)** | `~220+ tok/s` | **`121.9 agg tok/s`** (`30.5 / user`) | **`47.3 agg tok/s`** (`11.8 / user`) | *~220 – 260+ tok/s* |
| **Continuous Batching `C=8` (Aggregate)** | **`355.8 agg tok/s`** (`44.5 / user`) | **`191.1 agg tok/s`** (`23.9 / user`) | **`59.6 agg tok/s`** (`7.4 / user`) | *~350 – 420+ tok/s* |
| **Vision AnyRes-ViT `256×256` (ViT / Dec)** | `20.6 ms` ViT / `70.7` (32K MM) | **`40.99 ms`** ViT / **`55.0 tok/s`** | **`40.40 ms`** ViT / **`28.5 tok/s`** | *~38 ms ViT / ~85+ tok/s* |
| **Cold Prefill `N=2048` (`NextTok=45813`)** | `~4,400+ tok/s` | **`2,204.7 tok/s`** (`928.9 ms`, `<1s`!) | **`761.1 tok/s`** (`2,691 ms`) | *~3,600 – 4,400+ tok/s* |
| **Cold Prefill `N=4096` (`NextTok=54403`)** | **`4,428 tok/s`** (`5,614` @ 81K) | **`2,468.9 tok/s`** (`1,659 ms`, **`3.1×`**!) | **`902.4 tok/s`** (`4,539 ms`) | *~4,000 – 4,800+ tok/s* |
| **Warm SWA-Bridge Prefill `N=2048 / 4096`** | `103 ms` @ 82K L1-UVA | **`12,490.6`** / **`22,786.1 tok/s`** | **`4,066.8`** / **`8,023.8 tok/s`** | *~28,000+ tok/s* |
| **18.6K Live HTTP Long-Context Needle** | `3/3` Exact (up to 1M) | **`2,052 tok/s`** (`9.05 s`, Exact `ALPHA-7900XTX-9482`) | Supported (1M UVA Pool) | Supported (1M UVA Pool) |
| **Uncensored Overlay / Pack** | `3.94 MiB` Rank-2 (74 writers) | **`philbert440` v5 `792 MiB` Exact BF16 (16 writers, 0ms)** | Same `philbert440` v5 (0ms) | Same `philbert440` v5 (0ms) |
| **Live Production Audit** | **100% PASS** (`v1.5.2`) | **12 / 12 HTTP PASS** (`Collatz 27 @ 61.2 t/s`) | **Bit-Exact `45813`/`54403`** | Plug & Play |

---

## 4. RDNA 3 Hardware Microbench Discoveries & Engineering Optimizations

Rather than guessing, we microbenchmarked the EPYC 7K62 + RX 7900 XTX hardware directly and engineered 6 RDNA 3-specific breakthroughs:

1. **Strict-Ordered Sequential 128-bit `uint4` Posted-Write PCIe 4.0 P2P Prefill AllReduce (`0` DDR4 Traffic!)**:
   - Direct PCIe P2P **Reads** across EPYC Zen 2 IOD measured only **`8.18 GB/s`**, whereas **Posted-Write `uint4` sequential bursts** into peers' `hipDeviceMallocUncached` VRAM BAR measured **`20.19 GB/s/GPU` (`54.55 GB/s` 3-GPU ring aggregate)** — `4.85×` faster than interleaved uncached writes!
   - Combining local cached G128-INT8 packing (`960 GB/s`), sequential per-peer `uint4` posted writes, and strict PCIe §2.4.1 ordering via each peer's own uncached VRAM barrier flag lifted 3-GPU `N=2048` Cold Prefill by `+30.1%` alone (0 DDR4 contention!) while Decode retains the ultra-low-latency **1-Barrier Host Spin-AllReduce** (`1.92 ms/step = 23 µs/AR`).
2. **100% Lossless 41-Layer Global Expert-Level LRU Hot VRAM Cache (`~95%+` Hit Rate, `0` Graph Re-Captures)**:
   - Distributes VRAM capacity uniformly across all 41 MoE layers (`410/512 = 80.1%` on 3-GPU; `249/512 = 48.6%` on 2-GPU), sorted by router bias at boot, with a `164 KiB` L1-cached pointer table and zero-atomic rank-0 touch tracking.
   - OpenMP-parallel disjoint swaps with steady-state 2-hit admission avoid pinning excess host RAM so the `118.2 GiB` Engram table stays **100.0% resident in DDR4 Page Cache**, propelling 3-GPU `Batch C=8` to **`191.1 tok/s` (`+61%`)**, `Code-Edit` to **`163.8 tok/s`**, and `N=4096` Prefill to **`2,468.9 tok/s`** (`0 HSA OOM`!).
3. **Native RDNA 3 Hardware WMMA + 0-LDS DPP Warp Reductions (`gfx1100` Wave32)**:
   - Verified 256/256 bit-exact `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` and `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` across Prefill, Spec Verify (`M=2..16`), FP16 Router, and Expanded Flash-MLA, plus 0-LDS RDNA 3 DPP (`0x0B1/0x04E/0x104/0x108`) warp reductions and zero-spill VGPR `__launch_bounds__` (`0` spills, `0` Wave64 across all kernels).
4. **350W Full Power Unlock + AMD `COMPUTE` Profile + RunPM Disable (`hw_tune_amd.sh`)**:
   - Unlocks `GPU[2]` from its default `257W` cap to full **`350.0W`** via sysfs `power1_cap_max` (all 3 cards at `350.0W`), enables AMD **`COMPUTE` profile (`#4`)**, disables PCIe Runtime PM sleep (`power/control=on`), and locks DPM `high` (`FCLK=2301 MHz`, `MCLK=1249 MHz`, `SOCCLK=1500 MHz`).
5. **Exact `g < num_groups` Non-TP4 MoE Down Fix (`src/cuda/sm75_dequant_gemv.cu`)**:
   - Fixed a latent `g < 3` hardcode in the M=1 MoE Down kernel that previously dropped 25% of groups on TP=3 (`num_groups=4`) and 50% on TP=2 (`num_groups=6`), restoring 100% lossless exactness across all TP=2/3/4 configs.
6. **Host-Tier-Aware Adaptive Speculative Cap (`src/runtime/tp4_spec.cpp`)**:
   - On 2-GPU (`vram_moe_layers <= 24`), caps cold DFly2.1 trees to `M <= 3` while keeping `SpecMem K_mem_cap = 9`, boosting 2-GPU `Spec ZH` to **`33.9 tok/s`** and `Spec Code-Edit` to **`73.2 tok/s`** with `TVD = 0`.

---

## 5. Build, Uncensored v5 Overlay & Turnkey Launch (AMD ROCm)

### Step 1: Build with ROCm 7.1 (`gfx1100`)
```bash
git clone https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti.git
cd Hy4.1-Flash-4x2080Ti

cmake -S . -B build_hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHUATENG_USE_HIP=ON \
  -DAMDGPU_TARGETS=gfx1100

cmake --build build_hip -j$(nproc)
```

### Step 2: Optional — Download `philbert440` Unchained-v5 16-Writer Overlay (`792 MiB`, `0 ms` overhead)
HuaTeng natively supports exact BF16 Writer Overlays (16 dense output writers across `L10..L41` from [`philbert440/Hy4.1-flash-Unchained-v5`](https://huggingface.co/philbert440/Hy4.1-flash-Unchained-v5)), folded directly into FP16 weights at load time with **0 extra VRAM and 0 runtime latency overhead**:
```bash
# Place at /models/adapters/hy41_uncensor_v5_writers.safetensors (auto-detected by start_huateng_amd.sh)
```

### Step 3: Tune Hardware & Launch Your Recipe (`2` / `3` / `4` / `auto`)
```bash
# 1. Lock AMD DPM=high, CPU performance governor, THP=always & verify PCIe 4.0 x16
sudo ./scripts/hw_tune_amd.sh

# 2. Launch with turnkey recipe launcher (Tier-1 8192 VRAM KV, Tier-2 UVA auto-scales to 1M!):
./scripts/start_huateng_amd.sh 3 /models/Hy4.1-flash-INT4 8080   # Recipe B: 3x RX 7900 XTX (410/512 Expert-LRU)
./scripts/start_huateng_amd.sh 2 /models/Hy4.1-flash-INT4 8080   # Recipe A: 2x RX 7900 XTX (249/512 Expert-LRU)
./scripts/start_huateng_amd.sh 4 /models/Hy4.1-flash-INT4 8080   # Recipe C: 4x RX 7900 XTX (512/512 100% VRAM)
./scripts/start_huateng_amd.sh auto                            # Auto-detects GPU count!
```

### Step 4: Run Full Parity & Benchmark Suite
```bash
# Full decode / speculative / batch / vision / prefill suite on 3 GPUs or 2 GPUs:
./build_hip/huateng --model /models/Hy4.1-flash-INT4 --tp 3 --suite
./build_hip/huateng --model /models/Hy4.1-flash-INT4 --tp 2 --suite
```
