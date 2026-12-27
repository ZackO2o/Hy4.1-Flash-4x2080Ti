#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${ROOT_DIR}/build/huateng"

MODEL_DIR="${1:-/data/models/Hy4.1-flash-INT4}"
PORT="${2:-8080}"
MAX_SEQ="${3:-1048576}"
UNCENSOR_PATH="${HUATENG_UNCENSOR_PATH:-}"

if [ ! -x "${BIN}" ]; then
  echo "[HuaTeng] Binary not found at ${BIN}. Build first:"
  echo "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j\$(nproc)"
  exit 1
fi

echo "[HuaTeng v1.2.0] Ensuring NVIDIA persistence mode..."
nvidia-smi -pm 1 >/dev/null 2>&1 || true

EXTRA_ARGS=()
if [ -n "${UNCENSOR_PATH}" ] && [ -e "${UNCENSOR_PATH}" ]; then
  EXTRA_ARGS+=(--uncensor-pack "${UNCENSOR_PATH}")
fi

echo "[HuaTeng v1.2.0] Launching 4x RTX 2080 Ti Native C++20/CUDA SM75 Server..."
echo "  Model   : ${MODEL_DIR}"
echo "  Max Seq : ${MAX_SEQ}"
echo "  Listen  : http://0.0.0.0:${PORT}"
echo "  APIs    : /v1/chat/completions | /v1/responses | /v1/messages | /health | /metrics"
echo ""

exec "${BIN}" \
  --int4 \
  --tp4 \
  --model "${MODEL_DIR}" \
  --max-seq "${MAX_SEQ}" \
  --serve \
  --port "${PORT}" \
  "${EXTRA_ARGS[@]}"
