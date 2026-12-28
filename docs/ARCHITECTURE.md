# HuaTeng `v1.3.2` — Architecture & Execution Whitepaper

This document details the engineering internals of **HuaTeng `v1.3.2`**, a clean-room native C++20 / CUDA SM75 inference engine purpose-built to serve **`Tencent-Hunyuan/Hy4.1-flash-INT4`** (`63.5B` total parameters with `118.2 GiB` 4-layer DDR4 Engram, `1M` context, and `27-layer AnyRes-ViT` vision) on **4× NVIDIA RTX 2080 Ti 22GB** (`88 GiB` VRAM + `247 GiB` ECC DDR4).

---

## 1. Model Specification & Sharding Budget

| Parameter | Value | Sharding / Storage Placement |
| :--- | :--- | :--- |
| **Total Parameters** | **63.5B** (`~28B` active transformer + `118.2 GiB` 4-layer Engram) | Transformer INT4/FP16 sharded TP=4 across 4× 22GB GPUs; Engram in DDR4 Page-Cache |
| **Layers** | **42 Layers** (`12 DSA-MLA` + `30 SWA-512`) | Uniform TP=4 tensor parallelism |
| **Hidden / Vocab** | `H = 3,072`, `V = 120,832` | FP16 Master Router + Cert-INT8 LM-Head shadow for speculative rescore |
| **MoE Topology** | `128` routed experts (`16` active) + `1` shared expert | Packed SM75 W4A16 / W4A8 kernels (`0` register spills across all kernels) |
| **Vision Encoder** | **27-Layer AnyRes-ViT + 3D M-RoPE** | Primary GPU0 FP16 execution (`20.6 ms` cold / `0.15 ms` SHA-256 cache hit; `0-px` GUI click) |
| **Speculative Heads** | **DFly2.1 + LC-Head + ConfHead + SpecMem** | Replicated lightweight draft heads + optional `0.76 MiB` draft-only uncensor alignment |
| **Uncensor Adapter** | **Rank-2 Projection Delta** (`3.94 MiB/GPU`) | Resident in VRAM, pre-folded into NVLink AR + FFN epilogue (`0` extra latency); locked ON by default in `--serve` |
| **Max Context / Output** | **`1,048,576` tokens** / **`200,000` tokens** | 4-Tier KV Hierarchy (L1 Lossless FP16 UVA + Tier-1 VRAM + Tier-2 1M UVA + Tier-3 Incremental Prefix Cache) |

---

## 2. Zero-Copy Ingress & `O(N)` Trie BPE Tokenizer

Implemented in `src/runtime/openai_protocol.cpp`, `src/main.cpp`, and `src/tokenizer.cpp`:
- **Single-Pass `TopLevelJsonIndex`**: Indexes all top-level JSON request keys in one zero-allocation pass (`skip_json_val`), replacing ~25 redundant full-body scans on 100K-token multi-turn agent payloads.
- **`O(N)` Flat Trie + Zero-Alloc Integer-Pair BPE**: Replaces naive quadratic substring merges with a cache-friendly flat Trie + integer-pair priority queue, cutting 130K-token prompt encoding from `114.5 s` to **`62.1 ms` (`1,846×` speedup)**.
- **Canonical Greedy Punctuation Parity**: Matches official `tokenizer.json` 100% bit-exact on multi-character operators and URL/JSON delimiters (`://` → `1522`, `::` → `1663`, `->` → `1431`, `":"` → `10969`, `="` → `799`), eliminating URL corruption and accelerating parallel tool calls (`4.41 s → 0.84 s`).
- **Single-Encode `>1M` Rejection**: Prompts are tokenized once and forwarded via `pre_encoded_ids`, enforcing exact `>= max_context_tokens - 2` HTTP 400 validation prior to opening SSE headers without double-tokenizing 1M inputs.

---

## 3. Asymmetric Interconnect Exploitation (`NVLink Pairs + Cross-PCIe`)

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

## 4. 4-Tier 1M-Token KV Hierarchy, L1-UVA & H2 Split-K FlashMLA

To run up to **1,048,576 tokens** inside `88 GiB` VRAM with sub-200 ms warm agent latency and high long-context decode speed:

1. **L1 Resident Lossless FP16 UVA Prefix Cache (`~18.2 MiB`)**:
   - Keeps a pinned exact-FP16 snapshot of all 30 SWA-512 ring buffers alongside the active session prefix, cutting 96K–121K warm-turn KV restoration **`107×`** (`308.2 ms → 2.86–2.97 ms`) with zero multi-turn INT8 requantization drift — bringing **96K–121K Warm Agent TTFT** from `70–250 s` down to **`172–201 ms`**.
2. **Tier-1 VRAM (Hot Layer) + System/Tools Prefix Pinning**:
   - All **30 SWA-512** sliding-window layers stay in exact FP16 ring buffers.
   - All **12 DSA-MLA** layers maintain a compressed **Hot-VRAM-INT8** cache with **System/Tools Prefix Pinning** (up to `3,072` tokens) so agent system prompts and tool schemas never evict.
   - **1-Warp-Per-Row H2-Shared Split-K (`S=4`) Hot-VRAM FlashMLA** (`src/cuda/sm75_spec_verify.cu`, `105` registers, `0` spills, automatic zero-overhead short-context bypass): cuts 121K Hot-VRAM `draft` by **`-49.5%`** (`5.48 ms → 2.77–2.91 ms`) and `verify` by **`-21%`** (`29.19 ms → 23.05 ms`), lifting 121K Warm Decode to **`81.3–85.2 tok/s`** (`+23%–34%`), 121K Cold Decode to **`112.3 tok/s`**, and 211K RULER Decode to **`128.8 tok/s` (`3/3 exact`)**.
3. **Tier-2 NUMA Pinned UVA Pool (1M Tokens)**:
   - Full latent KV history resides in NUMA-pinned unified host memory scaling dynamically to **1,048,576 tokens**, queried sparsely by the **12/12 DSA Indexer** (`src/cuda/sm75_dsa_indexer.cu`, exact 12-probe + 18-iter binary threshold + NVLink pair-leader twin broadcast → **1M RULER `3/3` exact** at `3,892.6 tok/s` prefill).
4. **Tier-3 Incremental Host Prefix Cache + Incremental Salience Bloom**:
   - **Incremental CPU Salience** and **Incremental Tier-3 UVA Save** avoid re-scanning unchanged prefix tokens across multi-turn agent turns.
   - Paired with **`apply_eviction_bloom_hot_patch`**, rare needles (IDs, timestamps, cross-references) survive KV eviction with **`3/3` exact recall** from 26K to 1M.

---

## 5. Dedicated Continuous Batching (`sched_thread_`) & Watchdog

In `src/runtime/tp4_batch_sched.cpp`, inference execution runs on a single persistent background thread (`sched_thread_`) decoupled from HTTP connection threads:
- **Zero Leader-Thread Hijacking**: When an HTTP slot hits its stop condition, `sched_thread_` signals that request's condition variable immediately and retires its slot without waiting for longer peers (cutting Staggered C=4 `s0` wall time from `16,904 ms` to **`2,185 ms`**, `7.7×`).
- **Single-Step Interleave Pacer (`dec_steps = 1`)**: Interleaves chunked prefill slices with 1-step decode ticks across active slots, preserving interactive TTFT (`401 ms`) under concurrent load (`C=8: 355.8 tok/s`, `C=16: 432 tok/s`).
- **Short-Request Packed Preemption**: Prioritizes short incoming prompts into packed prefill batches so lightweight tool calls never queue behind 100K-token ingestions.
- **Independent GPU Stall Watchdog**: Tracks `active_since_s` and GPU progress ticks (`HUATENG_WATCHDOG_SECS`, default `120 s`), never false-firing after idle periods (`0` faults).

---

## 6. DFly2.1 Lossless Speculative Decoding (`TVD = 0`)

Implemented across `src/runtime/tp4_spec.cpp` and `src/cuda/sm75_spec_verify.cu`:
- **Async Root Engram Precompute**: `prepare_engram_root_slot0` overlaps DDR4 Engram table fetches with the DFly2.1 draft pass (`~1.36 ms`), hiding host memory latency.
- **Top-32 Per-Row Cert-INT8 LM-Head Rescore**: `sm75_dfly_rescore_top32_kernel` (`63` registers, `10,432 B` SMEM, `0` spills, `~12 µs`) rescores draft candidates against the certified INT8 LM-head projection to eliminate low-probability tree waste.
- **Flat High-Entropy `M=1` Marginal Bypass**: Skips low-yield draft branches automatically when target entropy is flat, preserving prose decode throughput (`91.1` CN / `85.6` EN tok/s).
- **SpecMem Sibling Integration**: Direct bypass threshold set to `6`, merging `2..5`-token n-gram matches as zero-cost sibling branches inside the verify tree (`504.5 tok/s` warm structured peak).
- **Coupled Gumbel-Max Verification (`TVD = 0`)**: Guarantees that accepted tokens follow the exact target probability distribution — zero distribution shift at both `T = 0.0` and `T > 0`.
- **Startup Graph Pre-Capture**: Pre-captures `Verify{2,3,4,6,7}`, `DFly{3,4,5,6,LC}`, and `top64_graphs_` CUDA Graphs at startup with zero runtime capture stalls.

---

## 7. Anti-Overthinking Guard, Tool Drift Rescue & Safety Invariants

Implemented in `src/runtime/tp4_spec.cpp`, `src/runtime/openai_protocol.cpp`, `src/runtime/sampler.cpp`, and `src/main.cpp`:
- **L1 Stack-Hashed 3/4-Gram Template-Stem CoT Guard**: A `5 KB` L1 open-addressed hash table (`~0.8 µs/check`, immune to multi-token speculative step jumps) monitors the active thinking window (`4-gram >= 10×` in 256 tokens / `3-gram >= 16×` in 220 tokens) to catch repetitive self-doubt / template-stem loops and smoothly close `</think>` so the model emits a complete final answer (`Collatz 996`: `23.31 s → 5.04 s`, `4.6×` faster; ambiguous Chinese prompt: `15.4–34 s → 7.05 s`, `-79%`).
- **Distinct 4-Tier `reasoning_effort` Budgets**: `none`/`off`/`no_think` (`0`), `low` (`512`), `medium` (`1280`), `high` (auto `<= 2048`), `xhigh` (`8192`) with proportional answer reservation and `32`-token sentence-boundary soft-close.
- **4-Path Tool Drift Rescue & Schema-Aware Strict Typing**: Parses canonical `<tool_calls:opensource>` plus rescued `<|调用|>`, mixed-width `<｜DSML｜>`, and `<tool_call>` formats (`write_typed_arg_json` coerces exact schema types `int`/`float`/`bool`/`object`/`array` while preserving Windows backslashes). Combines with `</think>` boundary hygiene and No-Tools logit suppression for **`0%` tag leakage**.
- **Generated-Only Repetition Penalty & Phase-Scoped 32-Gram Guard**: Applies repetition penalty strictly to generated tokens and scopes content loop detection by `phase_tok_start` (`32-gram / 11×`) so repetitive SVG geometry (`Pelican SVG` `high/medium/none` `3/3`) never false-triggers.
- **PTX Spill Gate**: Every build audits `ptxas -v` output and enforces **`SPILL_KERNELS = 0`**, **`WARNINGS = 0`**, **`ERRORS = 0`**.
