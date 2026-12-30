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
| **GPU Power / Clocks** | `GPU[0/1]`: `350W` cap · `GPU[2]`: `257W` VBIOS cap · DPM locked `high` | `rocm-smi --setperflevel high` locks `FCLK=2301 MHz`, `MCLK=1249 MHz`, `SOCCLK=1500 MHz` |
| **CPU** | **1× AMD EPYC 7K62** (`48C / 96T`, Single NUMA Node 0, `AVX2 + FMA`) | Unified NUMA memory domain; clean AVX2+FMA port of Engram & SpecMem kernels |
| **System Memory** | **256 GB (`247 GiB` usable) 8-Channel ECC DDR4-2133** (`8× 32 GB`) | Hosts `118.2 GiB` 4-layer Engram + Mapped Pinned DDR4 MoE tier (`27.96 GB/s/GPU`, `76–83 GB/s` agg) + 1M UVA KV |
| **Storage** | **476.9 GB SATA III SSD** (`/dev/sda`) | `HUATENG_KEEP_PAGE_CACHE=1` keeps shards warm in 256 GB RAM for **`~25s` warm reloads** |
| **Software Stack** | **Ubuntu 24.04 LTS** · **ROCm `7.1.0`** (`hipcc` / Clang 20) · **CMake + Ninja** | Pure native C++20 + HIP + rocBLAS — zero Python, zero PyTorch, zero vLLM |

---

## 2. Three Turnkey Multi-GPU Recipes (`2× / 3× / 4× RX 7900 XTX`)

Because `Hy4.1-flash-INT4` requires **`~71.3 GiB` aggregate VRAM** for all 41 MoE layers (`594 MiB/layer` at TP=3, `891 MiB/layer` at TP=2) plus dense attention, vision, DFly2.1, and KV caches, HuaTeng introduces **Dynamic Layered MoE VRAM/Pinned-DDR4 Tiering** (`src/runtime/tp4_loader.cpp`). At startup, HuaTeng queries free VRAM across all participating GPUs and automatically maximizes VRAM-resident MoE layers while placing the remaining tail layers in zero-copy **`hipHostMallocMapped` Pinned DDR4**:

<div align="center">
  <img src="./images/amd_rdna3_architecture.png" alt="HuaTeng AMD RDNA 3 Hardware Topology and 2/3/4-GPU Recipes" width="100%"/>
</div>

| Recipe | Command Flag | GPUs & Total VRAM | MoE Layer Placement (41 Layers) | Free VRAM/GPU | Status | Best Use Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Recipe A (2-GPU)** | `--tp 2` | `2× RX 7900 XTX` (`48 GiB`) | **`20/41` VRAM** (`17.40 GiB/GPU`) + **`21/41` Mapped DDR4** (`18.27 GiB/GPU`) | `950–1,048 MiB` | **Live Verified** | Dual-card workstation / budget 63.5B + Vision + 1M ctx |
| **Recipe B (3-GPU)** | `--tp 3` | `3× RX 7900 XTX` (`72 GiB`) | **`33/41` VRAM** (`19.14 GiB/GPU`) + **`8/41` Mapped DDR4** (`4.64 GiB/GPU`) | `600–900 MiB` | **Live Verified** | High-throughput daily coding/chat/multi-user server (`50–142 tok/s`) |
| **Recipe C (4-GPU)** | `--tp 4` | `4× RX 7900 XTX` (`96 GiB`) | **`41/41` 100% VRAM** (`17.83 GiB/GPU`) + **`0` Host Spill** | `~2.5+ GiB` | **Plug & Play Ready** | Zero host-PCIe MoE latency; full-VRAM flagship AMD performance |

> **Non-Power-of-2 TP=3 Engineering**: `Hy4.1-flash` has `32` attention heads and `1,536` MoE intermediate width. For `--tp 3`, HuaTeng partitions `1,536 / 3 = 512` (`0%` MoE skew!) and balances attention heads `11 / 11 / 10` (`KV = 22 / 22 / 20`) with exact rank-aware offset mapping — verified **100% bit-exact** against `--tp 2` (`NextTok = 45813` at `N=2048` and `54403` at `N=4096`).

---

## 3. Side-by-Side Live Measured Benchmarks: NVIDIA 4× 2080 Ti vs AMD 2× / 3× / 4× 7900 XTX

All NVIDIA `4× 2080 Ti`, AMD `3× 7900 XTX`, and AMD `2× 7900 XTX` numbers below are **100% live measured** on identical `Tencent-Hunyuan/Hy4.1-flash-INT4` weights. `4× 7900 XTX` projections are explicitly marked as *Projected* based on eliminating the 8 host MoE layers (`-5.9 ms/step` decode, `-660 ms` at `N=2048` prefill).

| Benchmark Workload | NVIDIA `4× RTX 2080 Ti 22GB` (CUDA SM75 · 41/41 VRAM · NVLink2) | AMD `3× RX 7900 XTX 24GB` (ROCm 7.1 · 33/41 VRAM · PCIe 4.0) | AMD `2× RX 7900 XTX 24GB` (ROCm 7.1 · 20/41 VRAM · PCIe 4.0) | AMD `4× RX 7900 XTX 24GB` (ROCm 7.1 · 41/41 VRAM · *Projected*) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Decode (`M=1`, EN / ZH)** | `~65–72 tok/s` (no-spec) | **`49.9 / 50.3 tok/s`** (`53.5` Graph peak) | **`23.1 / 23.8 tok/s`** | *~75–88 tok/s* |
| **Speculative Prose (`ZH / EN`, `TVD=0`)** | **`129.4 / 112.2 tok/s`** | **`52.5 – 59.4 tok/s`** (ZH) / `48.0` (EN) | **`29.8 tok/s`** (ZH) / **`27.0 tok/s`** (EN) | *~105 – 135+ tok/s* |
| **Speculative Code Generation (`T=0.0`)** | **`169.3 tok/s`** | **`68.8 – 74.4 tok/s`** | **`28.7 tok/s`** | *~140 – 175+ tok/s* |
| **Speculative Code Refactor / Edit** | **`305.0 tok/s`** | **`142.1 tok/s`** (`6.54 tok/step`) | **`46.7 – 49.3 tok/s`** (`4.23 tok/step`) | *~260 – 310+ tok/s* |
| **Continuous Batching `C=4` (Aggregate)** | `~220+ tok/s` | **`93.8 agg tok/s`** (`23.5 / user`) | **`36.8 agg tok/s`** (`9.2 / user`) | *~190 – 230+ tok/s* |
| **Continuous Batching `C=8` (Aggregate)** | **`355.8 agg tok/s`** (`44.5 / user`) | **`122.1 agg tok/s`** (`15.3 / user`) | **`44.4 agg tok/s`** (`5.5 / user`) | *~300 – 360+ tok/s* |
| **Vision AnyRes-ViT `256×256` (ViT / Dec)** | `20.6 ms` ViT / `70.7` (32K MM) | **`38.7 – 41.4 ms`** ViT / **`49.8 – 53.5 tok/s`** | **`50.9 ms`** ViT / **`25.1 tok/s`** | *~38 ms ViT / ~80+ tok/s* |
| **Cold Prefill `N=2048` (`NextTok=45813`)** | `~4,400+ tok/s` | **`1,309.7 tok/s`** (`1,564 ms`) | **`579.3 tok/s`** (`3,535 ms`) | *~2,800 – 3,400+ tok/s* |
| **Cold Prefill `N=4096` (`NextTok=54403`)** | **`4,428 tok/s`** (`5,614` @ 81K) | **`1,415.1 tok/s`** (`2,895 ms`) | **`669.0 tok/s`** (`6,123 ms`) | *~3,200 – 3,800+ tok/s* |
| **Warm SWA-Bridge Prefill `N=2048 / 4096`** | `103 ms` @ 82K L1-UVA | **`10,410 – 10,857`** / **`19,822.5 tok/s`** | **`3,938.1`** / **`7,846.9 tok/s`** | *~25,000+ tok/s* |
| **18.6K Live HTTP Long-Context Needle** | `3/3` Exact (up to 1M) | **`1,222 tok/s`** (`15.19s`, Exact `ALPHA-7900XTX-9482`) | Supported (1M UVA Pool) | Supported (1M UVA Pool) |
| **Uncensored Overlay / Pack** | `3.94 MiB` Rank-2 (74 writers) | **`philbert440` v5 `792 MiB` Exact BF16 (16 writers, 0ms)** | Same `philbert440` v5 (0ms) | Same `philbert440` v5 (0ms) |
| **Live Production Audit** | **100% PASS** (`v1.5.2`) | **12 / 12 HTTP PASS** · `10/10` Parity | **Bit-Exact `45813`/`54403`** | Plug & Play |

---

## 4. RDNA 3 Hardware Microbench Discoveries & Engineering Optimizations

Rather than guessing, we microbenchmarked the EPYC 7K62 + RX 7900 XTX hardware directly and engineered 5 RDNA 3-specific breakthroughs:

1. **Coherent Host Spin-AllReduce (`6.4×` faster than PCIe P2P on Zen 2 EPYC)**:
   - Direct `hipDeviceEnablePeerAccess` P2P reads between RX 7900 XTXs across the EPYC 7K62 Zen 2 I/O Die measured only **`4.37 GB/s`**, whereas `hipHostMallocMapped` Pinned DDR4 measured **`27.96 GB/s` solo / `76–83 GB/s` aggregate** across 3 GPUs.
   - HuaTeng therefore forces **1-Barrier Double-Buffered Host Spin-AllReduce** for decode (`1.92 ms` total across all 84 AllReduces = **`23 µs/AR`**!) and **Group-128 INT8 2× Compressed PCIe Prefill AllReduce** (`cos_sim > 0.99993`, 100% bit-exact NextTok).
2. **Native RDNA 3 Hardware WMMA (`gfx1100` Wave32)**:
   - Replaced scalar FMA fallbacks with verified 256/256 bit-exact `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` and `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` across Dense W4A8 GEMM, MoE Prefill, Router, and Expanded Flash-MLA (`Expand V`, `Expand KV`, `QK^T`, `PV`) — boosting 3-GPU Cold Prefill from **`797 tok/s → 1,415.1 tok/s` (`+77.6%`)**.
3. **AMD DPM Performance Locking (`hw_tune_amd.sh`)**:
   - Under Linux default `auto` DPM, bursty inference allowed `MCLK` to dip to `96 MHz` and `FCLK` to `1000 MHz`. Locking `rocm-smi --setperflevel high` pins `FCLK=2301 MHz`, `MCLK=1249 MHz` (full `960 GB/s`), and `SOCCLK=1500 MHz` — delivering immediate `+12%` C=4 batch and `+24%` Code-Edit gains.
4. **Tighter Dynamic VRAM Slab Allocation (`33/41` on 3-GPU, `20/41` on 2-GPU)**:
   - Squeezing one extra MoE layer into VRAM on both `--tp 3` (`32→33/41`, `19.14 GiB/GPU`) and `--tp 2` (`19→20/41`, `17.40 GiB/GPU`) trims host-DDR4 reads on every single token with zero OOM at `N=4096`.
5. **Host-Tier-Aware Adaptive Speculative Cap (`src/runtime/tp4_spec.cpp`)**:
   - On 2-GPU (`vram_moe_layers <= 24`), wide cold speculative trees (`M=7`) amplify host-DDR4 expert reads. Capping cold DFly2.1 trees to `M <= 3` while keeping `SpecMem K_mem_cap = 9` boosted 2-GPU ZH/Code speculative speed by **`+26% to +31%`** (`22.7 → 29.8 tok/s`) with zero regression.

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

# 2. Launch with turnkey recipe launcher:
./scripts/start_huateng_amd.sh 3 /models/Hy4.1-flash-INT4 8080 1048576   # Recipe B: 3x RX 7900 XTX (33/41 VRAM)
./scripts/start_huateng_amd.sh 2 /models/Hy4.1-flash-INT4 8080 1048576   # Recipe A: 2x RX 7900 XTX (20/41 VRAM)
./scripts/start_huateng_amd.sh 4 /models/Hy4.1-flash-INT4 8080 1048576   # Recipe C: 4x RX 7900 XTX (41/41 VRAM)
./scripts/start_huateng_amd.sh auto                                      # Auto-detects GPU count!
```

### Step 4: Run Full Parity & Benchmark Suite
```bash
# Full decode / speculative / batch / vision / prefill suite on 3 GPUs or 2 GPUs:
./build_hip/huateng --model /models/Hy4.1-flash-INT4 --tp 3 --suite
./build_hip/huateng --model /models/Hy4.1-flash-INT4 --tp 2 --suite
```
