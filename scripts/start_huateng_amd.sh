#!/usr/bin/env bash
set -euo pipefail

# HuaTeng v1.7.0 — AMD ROCm RDNA 3 (gfx1100) Turnkey 2 / 3 / 4-GPU Recipe Launcher
# Usage:
#   ./scripts/start_huateng_amd.sh [2|3|4|auto] [MODEL_DIR] [PORT] [MAX_SEQ_VRAM]
#
# Bottom-Line Alignment (Unified Engine with NVIDIA 4x RTX 2080 Ti):
#   - 1M Context : Tier-1 VRAM auto-adapts (65,536 on 4x / 8,192 on 2-3x); Tier-2 Pinned UVA auto-scales to 1,048,576!
#   - Uncensored : Auto-loads Unchained-v5 16-Writer BF16 overlay (0 extra VRAM, 0 ms overhead, locked ON)
#   - Lossless   : 100% DDR4 Engram + FP16 Master Router + Global Nucleus Coupled Gumbel-Max (TVD = 0)
#
# Recipes (24 GiB/GPU RX 7900 XTX):
#   Recipe A (--tp 2, 48 GiB VRAM) : 41/41 Elastic Expert-LRU (264->272/512 VRAM = 53.1%) · 8K Tier-1 VRAM + 1M UVA
#   Recipe B (--tp 3, 72 GiB VRAM) : 41/41 Elastic Expert-LRU (427->437.2/512 VRAM = 85.4%) · 8K Tier-1 VRAM + 1M UVA
#   Recipe C (--tp 4, 96 GiB VRAM) : 41/41 100% VRAM MoE (512/512, 0 Spill) · 64K Tier-1 VRAM (1.73 GiB free/GPU) + 1M UVA

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${HUATENG_BIN:-${ROOT_DIR}/build_hip/huateng}"

RECIPE="${1:-auto}"
MODEL_DIR="${2:-/models/Hy4.1-flash-INT4}"
PORT="${3:-8080}"
MAX_SEQ_ARG="${4:-}"
UNCENSOR_PATH="${HUATENG_UNCENSOR_PATH:-}"

if [ ! -x "${BIN}" ]; then
  echo "[HuaTeng AMD] Binary not found at ${BIN}. Build first:"
  echo "  cmake -S . -B build_hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DHUATENG_USE_HIP=ON -DAMDGPU_TARGETS=gfx1100"
  echo "  cmake --build build_hip -j\$(nproc)"
  exit 1
fi

# Auto-detect GPU count if RECIPE=auto
if [ "${RECIPE}" = "auto" ]; then
  if command -v rocm-smi >/dev/null 2>&1; then
    DETECTED=$(rocm-smi --showid 2>/dev/null | grep -cE '^GPU\[' || echo 4)
  else
    DETECTED=4
  fi
  if [ "${DETECTED}" -ge 4 ]; then TP=4
  elif [ "${DETECTED}" -eq 3 ]; then TP=3
  else TP=2
  fi
else
  TP="${RECIPE%gpu}"
fi

if [ "${TP}" != "2" ] && [ "${TP}" != "3" ] && [ "${TP}" != "4" ]; then
  echo "[HuaTeng AMD] ERROR: Unsupported GPU recipe '${RECIPE}'. Use 2, 3, 4, or auto."
  exit 1
fi

# Per-recipe optimal Tier-1 VRAM KV pool (Tier-2 Pinned UVA always auto-scales to 1,048,576 tokens!)
if [ -n "${MAX_SEQ_ARG}" ]; then
  MAX_SEQ="${MAX_SEQ_ARG}"
elif [ "${TP}" = "4" ]; then
  MAX_SEQ="65536"
else
  MAX_SEQ="8192"
fi

# Auto-detect Unchained-v5 16-Writer BF16 overlay (0 extra VRAM, 0 ms overhead)
if [ -z "${UNCENSOR_PATH}" ]; then
  for cand in \
    /models/adapters/hy41_uncensor_v5_writers.safetensors \
    /data/models/adapters/hy41_uncensor_v5_writers.safetensors \
    /data/adapters/hy41_uncensor_v5_writers.safetensors; do
    if [ -e "${cand}" ]; then
      UNCENSOR_PATH="${cand}"
      break
    fi
  done
fi

# Lock DPM performance level = high + 350W + COMPUTE profile if root
if [ "$(id -u)" -eq 0 ] && [ -x "${SCRIPT_DIR}/hw_tune_amd.sh" ]; then
  "${SCRIPT_DIR}/hw_tune_amd.sh"
elif command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --setperflevel high >/dev/null 2>&1 || true
fi

# Recommended ROCm / OpenMP runtime defaults for multi-GPU RDNA 3
export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-8}"
export HSA_ENABLE_SDMA="${HSA_ENABLE_SDMA:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

# On >=235 GiB RAM hosts, keep page cache warm for fast restarts (~25s reload on SATA SSD)
RAM_GIB=$(awk '/MemTotal:/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0)
if [ -z "${HUATENG_KEEP_PAGE_CACHE:-}" ] && [ "${RAM_GIB}" -ge 235 ]; then
  export HUATENG_KEEP_PAGE_CACHE=1
fi

EXTRA_ARGS=()
if [ -n "${UNCENSOR_PATH}" ] && [ -e "${UNCENSOR_PATH}" ]; then
  EXTRA_ARGS+=(--uncensor-pack "${UNCENSOR_PATH}")
fi

case "${TP}" in
  2) RECIPE_DESC="Recipe A (2x RX 7900 XTX 48 GiB | 41/41 Elastic Expert-LRU 264->272/512 VRAM + SDMA Prefill)" ;;
  3) RECIPE_DESC="Recipe B (3x RX 7900 XTX 72 GiB | 41/41 Elastic Expert-LRU 427->437.2/512 VRAM + SDMA Prefill)" ;;
  4) RECIPE_DESC="Recipe C (4x RX 7900 XTX 96 GiB | 41/41 100% VRAM MoE + 64K Tier-1 VRAM KV, Zero Spill)" ;;
esac

echo "[HuaTeng v1.7.0 AMD RDNA 3] Launching Native C++20/HIP (gfx1100) Inference Server..."
echo "  Recipe   : ${RECIPE_DESC}"
echo "  Model    : ${MODEL_DIR}"
echo "  Uncensor : ${UNCENSOR_PATH:-auto-detect/default}"
echo "  Max Seq  : ${MAX_SEQ} Tier-1 VRAM (Tier-2 UVA auto-scales to 1,048,576)"
echo "  PageCache: HUATENG_KEEP_PAGE_CACHE=${HUATENG_KEEP_PAGE_CACHE:-0} (Host RAM: ${RAM_GIB} GiB)"
echo "  Listen   : http://0.0.0.0:${PORT}"
echo "  APIs     : /v1/chat/completions | /v1/responses | /v1/messages | /health | /metrics"
echo ""

exec "${BIN}" \
  --int4 \
  --tp "${TP}" \
  --model "${MODEL_DIR}" \
  --max-seq "${MAX_SEQ}" \
  --serve \
  --port "${PORT}" \
  "${EXTRA_ARGS[@]}"
