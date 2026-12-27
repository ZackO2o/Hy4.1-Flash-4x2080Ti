# HuaTeng Uncensor Pack Format & Configuration Guide

HuaTeng supports **hot-swappable, zero-reload uncensoring** via a compact **`3.94 MiB/GPU`** Rank-2 output-projection subspace pack (`safetensors`) paired with an optional **`0.76 MiB`** draft-only DFly2.1 alignment adapter.

- **Zero model duplication**: Keep one single official `tencent/Hy4.1-flash-INT4` checkpoint on disk (~201 GB) and toggle between uncensored and stock base alignment per request or globally in real time.
- **Zero extra decode latency**: When `scales[l][2] == 0.0` (attention + shared FFN only), HuaTeng pre-folds $q_{\text{ffn}} = W_{\text{shared\_down}}^T v_{\text{ffn}}$ on GPU at load time and fuses the Rank-2 projection directly inside the NVLink AllReduce + FFN epilogue kernels.

---

## 1. Compatible Model & Uncensored Weight Sources

| Role | Repository | Platform | Notes |
| :--- | :--- | :---: | :--- |
| **Base Model (Required, INT4, ~201 GB / 132 shards)** | [`tencent/Hy4.1-flash-INT4`](https://huggingface.co/tencent/Hy4.1-flash-INT4) | Hugging Face | Official pre-quantized INT4 checkpoint (with 63.5B Engram, AnyRes-ViT & DFly2.1) |
| **Base Model (China Mirror)** | [`Tencent-Hunyuan/Hy4.1-flash-INT4`](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4) | ModelScope | Official China mirror of the same INT4 checkpoint |
| **Official BF16 Reference** | [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) / [`Tencent-Hunyuan/Hy4.1-flash`](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash) | HF / ModelScope | Full BF16 weights |
| **Uncensored INT4 Drop-In / Rank-2 Source (Recommended)** | [`0xMagnus/Hy4.1-flash-INT4-UNCENSORED`](https://huggingface.co/0xMagnus/Hy4.1-flash-INT4-UNCENSORED) | Hugging Face | Surgical orthogonal projection on dense output writers; routed INT4 experts, Engram, ViT & DFly2.1 stay byte-identical |
| **Abliterated BF16 Source** | [`mazinb/Hy4.1-flash-Abliterated`](https://huggingface.co/mazinb/Hy4.1-flash-Abliterated) | Hugging Face | Rank-2 orthonormal directional ablation (`Lucid`) |

> You may either load `0xMagnus/Hy4.1-flash-INT4-UNCENSORED` directly as `--model`, **or** keep the official `tencent/Hy4.1-flash-INT4` base checkpoint and load a `3.94 MiB` Rank-2 delta pack (`--uncensor-pack`) for instant runtime toggling between stock base (`+base`) and uncensored (`+uncensored`).

---

## 2. Main Model Rank-2 Uncensor Pack Schema (`hy41_uncensor_r2*.safetensors`)

Validated strictly by `Hy41Tp4Runner::load_uncensor_pack` (`src/runtime/tp4_loader.cpp`). Total payload size: **`4,129,272` bytes** (~`3.94 MiB` + JSON header ≈ `4,129,776` bytes).

### Required Tensors (All 5 Must Be Present, Exact Byte Sizes)

| Tensor Name | Dtype | Shape | Byte Size | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| `u_attn` | `F32` | `[42, 2, 3072]` | `1,032,192` | Rank-2 left output-projection vectors for Attention (`o_proj`), layers `0..41` |
| `v_attn` | `F32` | `[42, 2, 3072]` | `1,032,192` | Rank-2 right projection vectors for Attention (`o_proj`), layers `0..41` |
| `u_ffn` | `F32` | `[42, 2, 3072]` | `1,032,192` | Rank-2 left output-projection vectors for FFN (`shared_down` / `routed_up`), layers `0..41` |
| `v_ffn` | `F32` | `[42, 2, 3072]` | `1,032,192` | Rank-2 right projection vectors for FFN, layers `0..41` |
| `scales` | `F32` | `[42, 3]` | `504` | Per-layer `[attn_scale, shared_ffn_scale, routed_ffn_scale]` (`0.0` skips that writer with zero overhead) |

### Exact Runtime Projection Formula

For each transformer layer $l \in [0, 41]$ and hidden output vector $y \in \mathbb{R}^{3072}$ when the runtime uncensor flag is enabled:

$$y' = y - s_{l,c} \sum_{k=0}^{1} \langle y,\, v_{l,k} \rangle \, u_{l,k}$$

- $c = 0$: Attention `o_proj` branch (`u_attn`, `v_attn`, scale `scales[l][0]`)
- $c = 1$: MoE `shared_down` branch (`u_ffn`, `v_ffn`, scale `scales[l][1]`)
- $c = 2$: MoE `routed_up` branch (`u_ffn`, `v_ffn`, scale `scales[l][2]`)

### Reference Layer Schedule (`hy41_uncensor_r2_magnus.safetensors`)

| Layer Range | `scales[l][0]` (`attn`) | `scales[l][1]` (`shared_ffn`) | `scales[l][2]` (`routed_ffn`) | Fast-Path Kernel Mode |
| :--- | :---: | :---: | :---: | :--- |
| `L00 – L04` (5 layers) | `0.0` | `0.0` | `0.0` | Skipped (early representations untouched) |
| `L05 – L41` (37 layers, **74 writers**) | `1.0` | `1.0` | `0.0` | Pre-folded `q_ffn` fused directly into NVLink AR + `shared_routed_up` |

### Optional Safetensors `__metadata__`

```json
{
  "source": "0xMagnus/Hy4.1-flash-INT4-UNCENSORED",
  "method": "exact_rank2_output_proj",
  "writers": "74"
}
```

### Minimal Python Pack Builder Example

```python
import numpy as np
from safetensors.numpy import save_file

L, R, D = 42, 2, 3072
u_attn = np.zeros((L, R, D), dtype=np.float32)
v_attn = np.zeros((L, R, D), dtype=np.float32)
u_ffn  = np.zeros((L, R, D), dtype=np.float32)
v_ffn  = np.zeros((L, R, D), dtype=np.float32)
scales = np.zeros((L, 3), dtype=np.float32)

# Example: enable Attention + Shared FFN Rank-2 projection on layers 5..41
for l in range(5, 42):
    # Populate u_attn[l], v_attn[l], u_ffn[l], v_ffn[l] with your Rank-2 basis vectors
    scales[l] = [1.0, 1.0, 0.0]  # [attn, shared_ffn, routed_ffn]

save_file(
    {
        "u_attn": u_attn,
        "v_attn": v_attn,
        "u_ffn":  u_ffn,
        "v_ffn":  v_ffn,
        "scales": scales,
    },
    "/data/adapters/hy41_uncensor_r2_custom.safetensors",
    metadata={
        "source": "custom",
        "method": "exact_rank2_output_proj",
        "writers": "74",
    },
)
```

---

## 3. Optional Draft-Only DFly2.1 Alignment Pack (`hy41_dfly_unc_r32*.safetensors`)

When speculative decoding (`DFly2.1`) is active alongside an uncensor pack, HuaTeng can optionally load a tiny low-rank residual adapter (`~0.76 MiB`) applied **only to the drafter** so draft acceptance stays high when `uncensored=true` (**0% impact on target verification (`TVD = 0`)**, automatically linked to the live uncensor toggle).

| Tensor Name | Dtype | Shape | Required | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `dfly_unc_A` | `F16` or `BF16` | `[R, 3072]` | Yes | Low-rank down-projection (`1 <= R <= 64`, default `R = 64`) |
| `dfly_unc_B` | `F16` or `BF16` | `[3072, R]` | Yes | Low-rank up-projection (auto-transposed to `[R, 3072]` FP16 on load for coalesced `half2` reads) |
| `dfly_unc_bias` | `F16` or `BF16` | `[3072]` | Optional | Additive output residual bias |

Configure via environment variable:
```bash
# Custom draft alignment adapter (or set to "none" to disable)
export HUATENG_DFLY_UNC_PACK=/data/adapters/hy41_dfly_unc_r32_magnus.safetensors
```

---

## 4. CLI Flags, Auto-Discovery & Runtime API Controls

### Auto-Discovery Order (`--serve` mode)
If `--uncensor-pack` is not passed explicitly, HuaTeng automatically probes:
1. `/data/adapters/hy41_uncensor_r2_magnus.safetensors`
2. `/data/adapters/hy41_uncensor_r2.safetensors`

And for the optional draft alignment pack (if `HUATENG_DFLY_UNC_PACK` is unset):
1. `/data/adapters/hy41_dfly_unc_r32_magnus.safetensors`

### CLI Flags
```bash
# Load an explicit Rank-2 pack (default ON at startup)
./build/huateng --int4 --tp4 --model /data/models/Hy4.1-flash-INT4 \
  --uncensor-pack /data/adapters/hy41_uncensor_r2_magnus.safetensors \
  --serve --host 0.0.0.0 --port 8080

# Load the pack, but keep uncensoring OFF by default (opt-in per request)
./build/huateng --int4 --tp4 --model /data/models/Hy4.1-flash-INT4 \
  --uncensor-pack /data/adapters/hy41_uncensor_r2_magnus.safetensors \
  --uncensor-off \
  --serve --host 0.0.0.0 --port 8080
```

### Runtime Control Matrix (Zero Reload)

| Control Method | Example | Behavior |
| :--- | :--- | :--- |
| **Per-Request JSON Field** | `"uncensored": true` / `false` | Overrides server default for that request (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/nll`) |
| **Model ID Alias (Uncensored)** | `"model": "Hy4.1-flash-INT4+uncensored"` | Forces uncensored ON (works in any standard OpenAI GUI/SDK!) |
| **Model ID Alias (Stock Base)** | `"model": "Hy4.1-flash-INT4+base"` (also `+stock` / `-stock`) | Forces stock official alignment (`uncensored=false`) |
| **Query Global Default** | `GET /v1/uncensor` | Returns `{"loaded":true,"enabled":true,"pack":"..."}` |
| **Flip Global Default Live** | `POST /v1/uncensor` with `{"enabled": false}` (or `{"uncensored": false}`) | Switches server-wide default immediately without restart |
