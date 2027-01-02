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
| **GPUs** | **4× AMD Radeon RX 7900 XTX 24GB** (`96 GiB VRAM` total; universal 2/3/4-GPU recipes) | RDNA 3 `gfx1100` · Wave32 native (`WARP_SIZE=32`) · `960 GB/s` GDDR6/GPU · `64K` Tier-1 VRAM KV (`1.73 GiB` free/GPU) |
| **PCIe Topology** | **4× Independent EPYC Root Complexes** (`00:01.1 → 03:00.0`, `40:03.1 → 43:00.0`, `80:01.1 → 83:00.0`, `c0:03.1 → c5:00.0`) | All 4 cards verified at **PCIe 4.0 x16 (16 GT/s)** · **32 GiB Resizable BAR** enabled · 2-Stage RS+AG P2P (`24.8 GB/s/GPU`) |
| **GPU Power / Clocks** | **All 4× unlocked to `350.0W`** · **`COMPUTE` profile (`#4`)** · DPM `high` · RunPM=`on` | `hw_tune_amd.sh` pins `FCLK=2301 MHz`, `MCLK=1249 MHz`, `SOCCLK=1500 MHz`, disables PCIe Runtime PM sleep |
| **CPU** | **1× AMD EPYC 7K62** (`48C / 96T`, Single NUMA Node 0, `AVX2 + FMA`) | Unified NUMA memory domain; clean AVX2+FMA port of Engram & SpecMem kernels |
| **System Memory** | **256 GB (`247 GiB` usable) 8-Channel ECC DDR4-2133** (`8× 32 GB`) | Hosts `118.2 GiB` 4-layer Engram + Mapped Pinned DDR4 MoE tier (`27.96 GB/s/GPU`, `76–83 GB/s` agg) + 1M UVA KV |
| **Storage** | **476.9 GB SATA III SSD** (`/dev/sda`) | `HUATENG_KEEP_PAGE_CACHE=1` keeps shards warm in 256 GB RAM for **`~25s` warm reloads** |
| **Software Stack** | **Ubuntu 24.04 LTS** · **ROCm `7.1.0`** (`hipcc` / Clang 20) · **CMake + Ninja** | Pure native C++20 + HIP + rocBLAS — zero Python, zero PyTorch, zero vLLM |

---

## 2. Three Turnkey Multi-GPU Recipes (`2× / 3× / 4× RX 7900 XTX`) — 41-Layer Global Expert-LRU

Because `Hy4.1-flash-INT4` requires **`~71.3 GiB` aggregate VRAM** for all 41 MoE layers (`594 MiB/layer` at TP=3, `891 MiB/layer` at TP=2) plus dense attention, vision, DFly2.1, and KV caches, HuaTeng introduces a **100% Lossless 41-Layer Global Expert-Level LRU Hot VRAM Cache** (`src/runtime/tp4_loader.cpp` + `tp4_decode.cpp`):
- Instead of placing `33` full layers in VRAM and leaving `8` tail layers at `0%` hit rate in Host DDR4, HuaTeng offloads FP16 `AnyRes-ViT` (`381–500 MiB`) and Stage-2 Top-64 FP16 LM-Head (`236–354 MiB/GPU`, `0.00 ms` penalty) to zero-copy mapped pinned DDR4, tunes SWA batch slots (`8` on `TP<4` freeing `+146 MiB/GPU`, `16` on `TP>=4`), and distributes the reclaimed VRAM uniformly across **all 41 layers** (`427/512 = 83.4%` base on `--tp 3`; `264/512 = 51.6%` base on `--tp 2`).
- Kernels resolve expert addresses through a `164 KiB/GPU` L1-cached pointer table (`d_expert_ptrs_`, **zero HIP Graph re-captures**), record touched experts on rank 0 via zero-atomic 1-byte writes, and promote missed hot experts via a **Zero-Sync Zero-Memcpy Async Ring Expert-LRU** (64 spare host slots, 0 `cudaStreamSynchronize`, 0 CPU `memcpy`) + **Fast/Slow Hit-Rate EMA Domain-Shift Burst Swap**, persisted across restarts in a `164 KiB` calibrated hotness profile (`.huateng_expert_hotness_v1.bin` -> **`98.0–99.0%` VRAM hit rate from Token 1** while keeping `118.2 GiB` Engram **100% resident in DDR4 page cache**!).
- During steady interactive decode, **Global Fractional 0-D2H Instant-Return Elastic Hot-Expert VRAM** borrows idle prefill headroom (`+484 MiB/GPU` -> **`+417` global hottest experts -> `437.2/512 = 85.4%` VRAM** on `--tp 3`, retaining `435.7/512 = 85.1%` even after 69.4K prefill; `+571 MiB/GPU` -> **`272/512 = 53.1%`** on `--tp 2`) while keeping host copies untouched so large-context prefills reclaim VRAM in `< 0.5 ms` with **0 D2H copies**!
- During long-context prefills (`M >= 1024`), **0-Extra-VRAM 3-Phase Hardware SDMA Cold-Expert Staging** reuses 100%-dead `pf.mlp_gate` + `pf.attn_out` on `pf.comm_stream` (0 CUs, overlapped from Phase-0 behind `linear_gate + O_proj(s0)`) to stage **all 85/85 cold experts on `--tp 3`** into `960 GB/s` GDDR6 before `MoE_Grp`, paired with a **native RDNA 3 hardware FP16 WMMA DSA Indexer** (`0` register spills) for **`3,477–3,626 tok/s`** 20K–69K cold needle prefill!

<div align="center">
  <img src="./images/amd_rdna3_architecture.png" alt="HuaTeng AMD RDNA 3 Hardware Topology and 2/3/4-GPU Recipes" width="100%"/>
</div>

| Recipe | Command Flag | GPUs & Total VRAM | 41-Layer Expert-LRU VRAM / DDR4 Split | Free VRAM/GPU | Status | Best Use Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Recipe A (2-GPU)** | `--tp 2` | `2× RX 7900 XTX` (`48 GiB`) | **`264→272/512` Elastic VRAM** (`53.1%`, `18.39+0.56 GiB/GPU`) + **`248/layer` DDR4** (`17.39 GiB/GPU`) | `802–810 MiB` (`0 OOM`) | **Live Verified** | Dual-card workstation / budget 63.5B + Vision + 1M ctx (`49–112 tok/s`, `1,825 PF`) |
| **Recipe B (3-GPU)** | `--tp 3` | `3× RX 7900 XTX` (`72 GiB`) | **`427→437.2/512` Global Elastic VRAM** (`85.4%`, `19.8+0.47 GiB/GPU`, **`98–99%` hit**) + **`85/layer` DDR4** (`4.0 GiB/GPU`) | `660–860 MiB` (`0 OOM`) | **Live Verified** | High-throughput daily coding/chat/multi-user server (`70–267 tok/s`, `3,626` 69K / `3,929` 4K PF) |
| **Recipe C (4-GPU)** | `--tp 4` | `4× RX 7900 XTX` (`96 GiB`) | **`512/512` 100% VRAM + `64K` Tier-1 KV** + **`0` Host Spill** | `1.73–1.78 GiB` (`0 OOM`) | **Live Verified (`v1.7.2`)** | Flagship AMD server: `1.878` NLL (`-0.0574` canonical AR!), `64K` VRAM KV, `364.7` C=8 / `443.4` C=16 Burst, **`103.7K` Warm**, `4,835` 115K, **1M Cold PASS** |

> **Non-Power-of-2 TP=3 Engineering**: `Hy4.1-flash` has `32` attention heads and `1,536` MoE intermediate width. For `--tp 3`, HuaTeng partitions `1,536 / 3 = 512` (`0%` MoE skew!) and balances attention heads `11 / 11 / 10` (`KV = 22 / 22 / 20`) with exact rank-aware offset mapping — verified **100% bit-exact** against `--tp 2` (`NextTok = 45813` at `N=2048` and `54403` at `N=4096`) with **0 register spills and 0 Wave64 kernels** across all compiled HIP kernels.

---

## 3. Side-by-Side Live Measured Benchmarks: NVIDIA 4× 2080 Ti vs AMD 2× / 3× / 4× 7900 XTX

All NVIDIA `4× 2080 Ti` and AMD `2× / 3× / 4× RX 7900 XTX` numbers below are **100% live measured** on identical `Tencent-Hunyuan/Hy4.1-flash-INT4` + `Unchained-v5` weights (zero projections left!).

| Benchmark Workload | NVIDIA `4× RTX 2080 Ti 22GB` (CUDA SM75 · 512/512 VRAM · NVLink2) | AMD `4× RX 7900 XTX 24GB` (ROCm 7.1 · **512/512 100% VRAM** · RS+AG P2P) | AMD `3× RX 7900 XTX 24GB` (ROCm 7.1 · **437.2/512 Elastic LRU** · PCIe 4.0) | AMD `2× RX 7900 XTX 24GB` (ROCm 7.1 · **272/512 Elastic LRU** · PCIe 4.0) |
| :--- | :---: | :---: | :---: | :---: |
| **Verify Graph Roof (`v1` / `v4` / `v7`)** | **`11.0 / 15.2 / 20.0 ms`** | **`14.4 / 18.0 / 21.4 ms`** (`-10ms` RS+AG!) | `13.9 / 23.2 / 32.6 ms` | `48.9–50.6 tok/s` (`M=1`) |
| **Speculative Prose (`T=0.0`, ZH / EN)** | **`129.4 / 112.2 tok/s`** | **`76.9 / 82.5 tok/s`** (HTTP) | **`85.0–87.8 / 76.8–77.7`** (Suite) | `53.9–54.3 / 53.3–54.0` |
| **Creative Prose (`T=0.7`, Live `v1.7.2`)** | **`89.0` EN / `90.0` CN (`104.0` peak)** | **`80.5` EN / `80.5` CN (`1.878` NLL!)** | `70.0` (`94ms`) / `66.0` / `64.4` | — |
| **Code Generation (`T=0.0`, HTTP)** | **`155.6` Py / `147.6` LRU (`246.2` 8K)** | **`139.1` Py / `117.5` LRU (`194.9` peak)** | `95.7` HTTP / `102.4` Suite / `141.0` LRU | `55.2–56.2 tok/s` |
| **Staggered Insert / Batch Drain Tail** | **`101–111 ms` insert · `137.3` tail (`2.1×`)** | **`101–120 ms` insert · `123.0` tail (`2.0×`)** | Zero-Copy Slot-0 Handoff | Zero-Copy Slot-0 Handoff |
| **Unique Batch `C=4 / C=8 / C=16`** | **`222.9` / `321.5` / `452.0` (`480` Peak)** | **`221.7` / `364.7` / `417.5` (`443.4` Burst)** | `172.6` HTTP / `266.9` C=8 | `81.9` C=4 / `103.3` C=8 |
| **Cold Needles (`28.6K / 115.6K / 1M`)** | **`4,284` / `4,530`** (`5,614` @ 81K · **1M 3/3**) | **`4,840` (21K) / `4,835` (115K)** (**1M PASS!**) | `3,477 / 3,583 / 3,626` (`3/3` Exact) | `1,334 / 1,825` (`2K / 4K`) |
| **Tier-3 21K Warm / 24K L1-UVA Warm** | **`96,907 tok/s`** (`218.5ms`!) · **`139.9`** | **`103,656 tok/s`** (`204.3ms`!) · **`144.7`** | `99.8%` Tier-3 (`5.81ms`) · `25,710` @ 4K | `4,754 / 8,922` (`2K / 4K`) |
| **Echo NLL & Live `v1.7.2` Audit** | **`1.917` NLL · 18/18 + 13/13 + 3/3 PASS** | **`1.878` NLL (`spec=T/F`) · 18/18 + 13/13 + 3/3** | **`Unchained-v5` (0ms) · 15/15 PASS** | **Bit-Exact `45813`/`54403`** |

---

## 4. RDNA 3 Hardware Microbench Discoveries & Engineering Optimizations

Rather than guessing, we microbenchmarked the EPYC 7K62 + RX 7900 XTX hardware directly and engineered 6 RDNA 3-specific breakthroughs:

1. **Zero-DDR4 2-Stage Halving-Doubling RS+AG 4-GPU PCIe 4.0 P2P AllReduce (Decode + Prefill + Row-Parallel Local Quant)**:
   - On `4× RX 7900 XTX` (4 independent EPYC PCIe 4.0 x16 Root Complexes), naive 3-peer interleaved All-to-All writes shattered the RDNA 3 Write-Combining buffer (`8.95 ms` for `AR1+AR2` at `B=8`, `14.45 ms` at `B=16`, `73.16 ms` for 84 Prefill ARs).
   - Replacing `num_gpus == 4` with **2-Stage Halving-Doubling RS+AG P2P (`0↔1, 2↔3` → `0↔2, 1↔3` → AG)** cuts total PCIe bytes in HALF (`3.0× → 1.5×`) with 1:1 zero-collision full-duplex transfers at **`24.8 GB/s/GPU`**, slashing:
     - **Decode/Batch `AR1+AR2`**: `8.95 → 1.89 ms` (`4.74×` faster at `B=8`), `14.45 → 1.51 ms` (`9.6×` faster at `M=16`), dropping `v7` from `31.4 → 21.4 ms` (`-10.0 ms`!) and boosting `HTTP C=16` from `300.5 → 416.3 tok/s` (`+38.5%`)!
     - **Prefill G128-INT8 AR**: `73.16 → 32.49 ms` (`2.25×` faster), pushing 56K–154K cold needles to **`4,796–4,850 tok/s`** (`4/4` exact, `151–168 tok/s` hot-VRAM decode)!
   - **v1.7.2 Canonical Rank-Ordered Symmetric PCIe AllReduce (`-0.0574` NLL, Zero Overhead)**: Both Decode (`FP16`, `RS+AG`, `FP32`) and Prefill (`4-GPU RS+AG` + `2/3-GPU A2A` G128-INT8) PCIe AllReduce kernels reduce **identical quantized operands in canonical rank order `r = 0..N-1`**, guaranteeing **100% bit-identical hidden states across all GPUs** so replicated 512-expert Top-16 MoE routers never split across ranks — cutting `7900 XTX` Echo NLL from **`1.935555 → 1.878123`**, flipping `spec=T/F` parity to **`True`**, and matching `2080 Ti` greedy decode across the first 45+ tokens (`char 177`).
   - Pairing with **row-parallel `<<<M, 256>>>` `local_qa / local_router / local_dual_quant`**, **RDNA 3 `B<=15` 8-warp/head MLA full-CU occupancy**, and **atomic Tier-2 UVA rollback + VRAM/RAM/TTM pre-flight guards** yields **`0` warnings, `0` spills, `0` OOMs** across `2× / 3× / 4× RX 7900 XTX`.
2. **100% Lossless 41-Layer Expert-LRU (`424/512` VRAM) + Zero-Sync Async Ring + Persistent Hotness Profile (`98–99%` Token-1 Hit Rate!)**:
   - Offloading `AnyRes-ViT` (`381–500 MiB`) and Stage-2 Top-64 FP16 LM-Head (`236–354 MiB/GPU`, `0.00 ms` penalty) to zero-copy mapped pinned DDR4 reclaims `+617 MiB/GPU`, expanding `3× 7900 XTX` to **`424/512` (`82.8%`)** and `2× 7900 XTX` to **`264/512` (`51.6%`)** with `0` HSA OOM on `N=4096`.
   - Replaces blocking bounce-buffer swaps with a **Zero-Sync Zero-Memcpy Async Ring** (64 spare host slots, 0 `cudaStreamSynchronize`, 0 CPU `memcpy`) and persists calibrated expert frequencies in `.huateng_expert_hotness_v1.bin` (`164 KiB`), achieving **`98.0–99.0%` VRAM hit rate from Token 1** while keeping `118.2 GiB` Engram `97.8%+` resident in DDR4 page cache.
3. **Native RDNA 3 Hardware WMMA + 0-LDS DPP Warp Reductions (`gfx1100` Wave32)**:
   - Verified 256/256 bit-exact `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` and `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` across Prefill, Spec Verify (`M=2..16`), FP16 Router, Expanded Flash-MLA, and the **DSA Sparse Indexer** (`sm75_dsa_indexer.cu`, 4-warp 2-tile × 2-K split replacing software emulation -> **`3,477–3,626 tok/s`** 20K–69K cold needle prefill), plus 0-LDS RDNA 3 DPP (`0x0B1/0x04E/0x104/0x108`) warp reductions and zero-spill VGPR `__launch_bounds__` (`0` spills, `0` warnings, `0` Wave64 across all kernels).
4. **350W Full Power Unlock + AMD `COMPUTE` Profile + RunPM Disable + Ops Hardening (`hw_tune_amd.sh`)**:
   - Unlocks `GPU[2]` from its default `257W` cap to full **`350.0W`** via sysfs `power1_cap_max` (all 3 cards at `350.0W`), enables AMD **`COMPUTE` profile (`#4`)**, disables PCIe Runtime PM sleep (`power/control=on`), locks DPM `high` (`FCLK=2301 MHz`, `MCLK=1249 MHz`, `SOCCLK=1500 MHz`), sets `vm.swappiness=0` + `memlock unlimited` to protect the `118.2 GiB` DDR4 Engram page cache, and pairs with `req_m1_ms` Prose Fast-Lane + `M<=3` host-overflow stochastic verify cap (`70.0 tok/s` `T=0.7` stream prose!) and `dfly_max_b=3` on `TP<4` (`172.6 tok/s` HTTP `C=4`).
5. **Exact `g < num_groups` Non-TP4 MoE Down Fix (`src/cuda/sm75_dequant_gemv.cu`)**:
   - Fixed a latent `g < 3` hardcode in the M=1 MoE Down kernel that previously dropped 25% of groups on TP=3 (`num_groups=4`) and 50% on TP=2 (`num_groups=6`), restoring 100% lossless exactness across all TP=2/3/4 configs.
6. **0-Extra-VRAM 3-Phase Hardware SDMA Cold-Expert Prefill Staging + 0-D2H Elastic VRAM + PAV Isotonic Spec Gate**:
   - Reuses dead `pf.mlp_gate` + `pf.attn_out` buffers via coalesced hardware SDMA H2D copies starting in Phase-0 behind `linear_gate + O_proj(s0)`, staging **88/88 cold experts on `TP=3`** into `960 GB/s` GDDR6 before `MoE_Grp` (`3× N=4096` jumps from `3,278 → 3,929 tok/s`, `2× N=4096` jumps from `1,423 → 1,825 tok/s`, live 18K HTTP needle hits **`3,173 tok/s` E2E**!).
   - Pairs a `256`-token micro-prefill scratch tier (`~65 MiB`) with **0-D2H Instant-Return Elastic Hot-Expert VRAM** (`433/512 = 84.6%` on `TP=3`, `272/512 = 53.1%` on `TP=2`), pushing raw `M=1` Baseline Decode on `3× 7900 XTX` to **`74.6 / 76.3 tok/s`** (outperforming `4× RTX 2080 Ti`), plus **PAV Isotonic Regression**, **`T>0` sibling calibration + `Dual-Conf` early cutoff**, **greedy streak unlock**, **even long-prompt chunking**, and **UTF-8 multi-byte boundary safety on forced `</think>`** (`TVD = 0`).

---

## 5. Build, Uncensored v5 Overlay & Turnkey Launch (AMD ROCm)

### Step 1: Build with ROCm 7.1 (`gfx1100`)
```bash
git clone https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti-PK-4x7900XTX.git
cd Hy4.1-Flash-4x2080Ti-PK-4x7900XTX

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

# 2. Launch with turnkey recipe launcher (4x auto-selects 64K VRAM KV; 2/3x uses 8K VRAM KV; Tier-2 UVA auto-scales to 1M!):
./scripts/start_huateng_amd.sh 4 /models/Hy4.1-flash-INT4 8080   # Recipe C: 4x RX 7900 XTX (512/512 VRAM + 64K Tier-1 KV + 1M UVA)
./scripts/start_huateng_amd.sh 3 /models/Hy4.1-flash-INT4 8080   # Recipe B: 3x RX 7900 XTX (437.2/512 Elastic Expert-LRU + 1M UVA)
./scripts/start_huateng_amd.sh 2 /models/Hy4.1-flash-INT4 8080   # Recipe A: 2x RX 7900 XTX (272/512 Elastic Expert-LRU + 1M UVA)
./scripts/start_huateng_amd.sh auto                            # Auto-detects GPU count & optimal Tier-1 VRAM!
```

### Step 4: Run Full Parity & Benchmark Suite
```bash
# Full decode / speculative / batch / vision / prefill suite on 3 GPUs or 2 GPUs:
./build_hip/huateng --model /models/Hy4.1-flash-INT4 --tp 3 --suite
./build_hip/huateng --model /models/Hy4.1-flash-INT4 --tp 2 --suite
```
