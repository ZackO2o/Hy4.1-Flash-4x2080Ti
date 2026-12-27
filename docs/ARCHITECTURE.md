# HuaTeng `v1.0.0` — Architecture & Execution Whitepaper

This document details the engineering internals of **HuaTeng `v1.0.0`**, a clean-room native C++20 / CUDA SM75 inference engine purpose-built to serve **`Tencent-Hunyuan/Hy4.1-flash-INT4`** (`63.5B` total parameters with `118.2 GiB` 4-layer DDR4 Engram, `1M` context, and `27-layer AnyRes-ViT` vision) on **4× NVIDIA RTX 2080 Ti 22GB** (`88 GiB` VRAM + `247 GiB` ECC DDR4).

---

## 1. Model Specification & Sharding Budget

| Parameter | Value | Sharding / Storage Placement |
| :--- | :--- | :--- |
| **Total Parameters** | **63.5B** (`~28B` active transformer + `118.2 GiB` 4-layer Engram) | Transformer INT4/FP16 sharded TP=4 across 4× 22GB GPUs; Engram in DDR4 Page-Cache |
| **Layers** | **42 Layers** (`12 DSA-MLA` + `30 SWA-512`) | Uniform TP=4 tensor parallelism |
| **Hidden / Vocab** | `H = 3,072`, `V = 120,832` | FP16 Master Router + Cert-INT8 LM-Head shadow for speculative rescore |
| **MoE Topology** | `128` routed experts (`16` active) + `1` shared expert | Packed SM75 W4A16 / W4A8 kernels (`0` register spills across all kernels) |
| **Vision Encoder** | **27-Layer AnyRes-ViT + 3D M-RoPE** | Primary GPU0 FP16 execution (`20.6 ms` cold / `0.15 ms` SHA-256 cache hit) |
| **Speculative Heads** | **DFly2.1 + LC-Head + ConfHead + SpecMem** | Replicated lightweight draft heads (`~1.36 ms` per draft pass) |
| **Uncensor Adapter** | **Rank-2 Projection Delta** (`3.94 MiB/GPU`) | Resident in VRAM; toggled per-request in O(1) without weight reload |
| **Max Context / Output** | **`1,048,576` tokens** / **`200,000` tokens** | 3-Tier KV Hierarchy (VRAM + NUMA Pinned UVA + Host Prefix Cache) |

---

## 2. Asymmetric Interconnect Exploitation (`NVLink Pairs + Cross-PCIe`)

Commodity 4× RTX 2080 Ti dual-socket servers exhibit an asymmetric interconnect topology:
- **Intra-Pair (`GPU0 ⇄ GPU1`, `GPU2 ⇄ GPU3`)**: Dual NVLink bridges delivering **`51.56 GB/s`** bidirectional peer bandwidth (`2 × 25.781 GB/s`).
- **Inter-Pair (`{GPU0,1} ⇄ {GPU2,3}`)**: PCIe Gen3 ×16 crossing dual-socket NUMA / UPI (`~11–12 GB/s`).

HuaTeng implements **Split-2-Channel AllReduce** (`src/cuda/sm75_tp4_allreduce.cu`):
1. **Phase 1 (Intra-Pair NVLink Reduce)**: Exact FP16 peer-to-peer reduce over NVLink (`51.56 GB/s`, zero quantization loss).
2. **Phase 2 (Cross-PCIe Inter-Pair Exchange)**:
   - For **`M < 16`** (latency-bound single-stream / small-batch decode): Exact FP16 via **NUMA-pinned lock-free Host-Mailbox** (`< 2 µs` latency).
   - For **`M >= 16`** (bandwidth-bound C=16 burst & prefill): **`tp4_split2ch_g128i8_ar_kernel`** compresses cross-PCIe payloads via per-group-128 symmetric INT8 (`2×` wire-bandwidth reduction) while keeping intra-pair NVLink exact FP16.
3. **Phase 3 (Intra-Pair NVLink Broadcast)**: Exact FP16 broadcast within each NVLink pair.

---

## 3. 3-Tier 1M-Token KV Hierarchy & Eviction-Bloom Needle Protection

To run up to **1,048,576 tokens** inside `88 GiB` VRAM without collapsing retrieval accuracy:

1. **Tier-1 VRAM (Hot Layer)**:
   - All **30 SWA-512** sliding-window layers stay in exact FP16 ring buffers.
   - All **12 DSA-MLA** layers maintain a compressed **Hot-VRAM-INT8** cache (`98.0 tok/s` decode at 26K context) with bounded middle-zone tracking (`hot_vram_mid_toks_`).
2. **Tier-2 NUMA Pinned UVA Pool**:
   - Full latent KV history resides in NUMA-pinned unified host memory (`65,536` hot UVA slots scaling dynamically to `1M`), read directly over PCIe by the **12/12 DSA Indexer** top-K sparse attention kernels (`src/cuda/sm75_dsa_indexer.cu`).
3. **Tier-3 Host Prefix Cache + 2-Pass Salience Guard**:
   - Completed session prefixes serialize into host RAM for **`441–475 ms` warm restores** on 26K–52K multi-turn prompts.
   - During KV eviction, **`salience_guard.cpp`** runs a **2-pass document-wide rarity filter** paired with **`apply_eviction_bloom_hot_patch`** (covering full `kept_mask` tails and isolating short-context EMA state), protecting rare needle tokens (IDs, timestamps, cross-references) so both 26K and 52K 3-needle benchmarks hit **3/3 exact recall**.

---

## 4. Dedicated Continuous Batching (`sched_thread_`)

In `src/runtime/tp4_batch_sched.cpp`, inference execution runs on a single persistent background thread (`sched_thread_`) decoupled from HTTP connection threads:
- **Zero Leader-Thread Hijacking**: When an HTTP slot completes its stop condition, `sched_thread_` signals that request's condition variable immediately and retires its slot without waiting for longer peers (reducing Staggered C=4 `s0` wall time from `16,904 ms` to **`2,185 ms`**).
- **Single-Step Interleave Pacer (`dec_steps = 1`)**: Interleaves chunked prefill slices with 1-step decode ticks across active slots, preserving interactive TTFT (`401 ms`) under concurrent load.
- **Short-Request Packed Preemption**: Prioritizes short incoming prompts into packed prefill batches so lightweight tool calls never queue behind 50K-token ingestions.

---

## 5. DFly2.1 Lossless Speculative Decoding (`TVD = 0`)

Implemented across `src/runtime/tp4_spec.cpp` and `src/cuda/sm75_spec_verify.cu`:
- **Async Root Engram Precompute**: `prepare_engram_root_slot0` overlaps DDR4 Engram table fetches with the DFly2.1 draft pass (`~1.36 ms`), hiding host memory latency.
- **Top-32 Per-Row Cert-INT8 LM-Head Rescore**: `sm75_dfly_rescore_top32_kernel` (`63` registers, `10,432 B` SMEM, `0` spills, `~12 µs`) rescores draft candidates against the certified INT8 LM-head projection to eliminate low-probability tree waste.
- **SpecMem Sibling Integration**: Direct bypass threshold set to `6`, merging `2..5`-token n-gram matches as zero-cost sibling branches inside the verify tree.
- **Coupled Gumbel-Max Verification (`TVD = 0`)**: Guarantees that accepted tokens follow the exact target probability distribution — zero distribution shift at both `T = 0.0` and `T > 0`.
- **Lean Startup Graph Pre-Capture**: Pre-captures `Verify{2,3,4,6,7}` and `DFly{3,4,5,6,LC}` CUDA Graphs in **`220 ms`** while keeping `322–426 MiB` free VRAM headroom across all four GPUs.

---

## 6. Zero-Leak Output FSM & Production Safety Invariants

Implemented in `src/runtime/openai_protocol.cpp` and `src/runtime/sampler.cpp`:
- **Mixed-Width DSML Hardening**: Strips and parses both full-width (`<｜DSML｜>`) and half-width (`<dsml:`) tool delimiters across chunk boundaries with **0% leakage** in streaming SSE tool calls.
- **Generated-Only Repetition Penalty & Phase-Scoped Loop Guard**: Penalty applies strictly to generated tokens (never distorting prompt citations); `detect_repetition_loop` scopes by `phase_tok_start` and uses `32-gram / 11×` for content so repetitive SVG geometry (`high pelican`) never false-triggers.
- **Proportional Reasoning Budget + Soft-Close**: Reserves answer budget proportionally and initiates a `32-token` sentence-boundary soft-close before closing `<think>`, ensuring complex outputs complete cleanly with `finish_reason: "stop"`.
- **PTX Spill Gate**: Every build audits `ptxas -v` output and enforces **`SPILL_KERNELS = 0`**, **`WARNINGS = 0`**, **`ERRORS = 0`**.
