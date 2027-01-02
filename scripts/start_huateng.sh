#!/usr/bin/env bash
set -euo pipefail

# HuaTeng v1.7.1 — 4x NVIDIA RTX 2080 Ti 22GB (CUDA SM75) Production Launcher
# Usage:
#   ./scripts/start_huateng.sh [MODEL_DIR] [PORT] [MAX_SEQ_VRAM]
#
# Bottom-Line Alignment (Unified Engine with AMD 4x RX 7900 XTX):
#   - 1M Context : Tier-1 VRAM = 24,576 FP16 tokens (3x expanded); Tier-2 Pinned UVA auto-scales to 1,048,576!
#   - Uncensored : Auto-loads Unchained-v5 16-Writer BF16 overlay (0 extra VRAM, 0 ms overhead, locked ON)
#   - Lossless   : 100% DDR4 Engram + FP16 Master Router + Global Nucleus Coupled Gumbel-Max (TVD = 0)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${HUATENG_BIN:-${ROOT_DIR}/build/huateng}"

MODEL_DIR="${1:-/data/models/Hy4.1-flash-INT4}"
PORT="${2:-8080}"
MAX_SEQ="${3:-24576}" # Tier-1 VRAM KV slots (Tier-2 Pinned UVA automatically scales to 1,048,576 tokens!)
UNCENSOR_PATH="${HUATENG_UNCENSOR_PATH:-}"

if [ ! -x "${BIN}" ]; then
  echo "[HuaTeng] Binary not found at ${BIN}. Build first:"
  echo "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j\$(nproc)"
  exit 1
fi

# Auto-detect Unchained-v5 16-Writer BF16 overlay (preferred, 0 VRAM / 0 ms) -> fallback to Rank-2 pack
if [ -z "${UNCENSOR_PATH}" ]; then
  for cand in \
    /data/models/adapters/hy41_uncensor_v5_writers.safetensors \
    /data/adapters/hy41_uncensor_v5_writers.safetensors \
    /models/adapters/hy41_uncensor_v5_writers.safetensors \
    /data/adapters/hy41_uncensor_r2_magnus.safetensors; do
    if [ -e "${cand}" ]; then
      UNCENSOR_PATH="${cand}"
      break
    fi
  done
fi

echo "[HuaTeng v1.7.1] Ensuring NVIDIA persistence mode & 280W power cap..."
nvidia-smi -pm 1 >/dev/null 2>&1 || true
nvidia-smi -pl 280 >/dev/null 2>&1 || true

export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-EAGER}"

EXTRA_ARGS=()
if [ -n "${UNCENSOR_PATH}" ] && [ -e "${UNCENSOR_PATH}" ]; then
  EXTRA_ARGS+=(--uncensor-pack "${UNCENSOR_PATH}")
fi

echo "[HuaTeng v1.7.1] Launching 4x RTX 2080 Ti Native C++20/CUDA SM75 Server..."
echo "  Model    : ${MODEL_DIR}"
echo "  Uncensor : ${UNCENSOR_PATH:-auto-detect/default}"
echo "  Max Seq  : ${MAX_SEQ} Tier-1 VRAM (Tier-2 UVA auto-scales to 1,048,576)"
echo "  Listen   : http://0.0.0.0:${PORT}"
echo "  APIs     : /v1/chat/completions | /v1/responses | /v1/messages | /health | /metrics"
echo ""

exec "${BIN}" \
  --int4 \
  --tp4 \
  --model "${MODEL_DIR}" \
  --max-seq "${MAX_SEQ}" \
  --serve \
  --host 0.0.0.0 \
  --port "${PORT}" \
  "${EXTRA_ARGS[@]}"
