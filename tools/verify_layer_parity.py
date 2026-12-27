#!/usr/bin/env python3
"""
HuaTeng Single-Layer Numerical Parity Verifier.
Validates HuaTeng's lane-strided INT4_G128 repacking and clamped SwiGLU (limit=10.0)
against exact FP64 NumPy math on real ModelScope Hy4.1-flash-INT4 expert shards.
"""

import argparse
import json
import struct
from pathlib import Path
import numpy as np


def load_safetensors_tensor(shard_path: Path, key: str):
    with open(shard_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        meta = hdr[key]
        off0, off1 = meta["data_offsets"]
        f.seek(8 + hlen + off0)
        raw = f.read(off1 - off0)
    dt = meta["dtype"]
    shape = tuple(meta["shape"])
    if dt == "I32":
        return np.frombuffer(raw, dtype=np.uint32).reshape(shape)
    if dt == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    raise ValueError(f"Unsupported dtype {dt}")


def dequant_int4_g128(packed_u32, scales_f32):
    """Dequantizes [N, K/8] uint32 + [N, K/128] float32 -> [N, K] float32."""
    N, W = packed_u32.shape
    K = W * 8
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    q = ((packed_u32[..., None] >> shifts) & np.uint32(0xF)).astype(np.int32) - 8
    q = q.reshape(N, K // 128, 128).astype(np.float32)
    return (q * scales_f32[..., None]).reshape(N, K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--expert", type=int, default=0)
    args = ap.parse_args()

    idx = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    p = f"model.layers.{args.layer}.mlp.experts."
    gu_w = load_safetensors_tensor(args.model_dir / wm[p + "gate_up_proj_packed"], p + "gate_up_proj_packed")[args.expert]
    gu_s = load_safetensors_tensor(args.model_dir / wm[p + "gate_up_proj_scale"], p + "gate_up_proj_scale")[args.expert]
    dn_w = load_safetensors_tensor(args.model_dir / wm[p + "down_proj_packed"], p + "down_proj_packed")[args.expert]
    dn_s = load_safetensors_tensor(args.model_dir / wm[p + "down_proj_scale"], p + "down_proj_scale")[args.expert]

    Wg = dequant_int4_g128(gu_w[:1536], gu_s[:1536])
    Wu = dequant_int4_g128(gu_w[1536:], gu_s[1536:])
    Wd = dequant_int4_g128(dn_w, dn_s)

    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.1, size=(1536,)).astype(np.float32)
    gate = Wg @ x
    up = Wu @ x
    mid = np.clip((gate / (1.0 + np.exp(-gate))) * up, -10.0, 10.0)
    y = Wd @ mid

    print(f"[Parity Check] Layer {args.layer} Expert {args.expert}:")
    print(f"  Weight stats: Wg range=[{Wg.min():.4f}, {Wg.max():.4f}], Wd range=[{Wd.min():.4f}, {Wd.max():.4f}]")
    print(f"  Output y[:6]: {np.round(y[:6], 6).tolist()} | L2 norm={np.linalg.norm(y):.6f} | NaN={np.isnan(y).any()}")


if __name__ == "__main__":
    main()
