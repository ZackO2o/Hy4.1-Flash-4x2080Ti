#!/usr/bin/env bash
set -euo pipefail

# HuaTeng v1.0.0 — System & GPU Hardware Tuning Script (4x RTX 2080 Ti 22GB)
# Run with root privileges before launching the inference server.

POWER_LIMIT_W="${HUATENG_GPU_PL:-280}"

echo "[HuaTeng hw-tune] Optimizing 4x RTX 2080 Ti host for low-jitter TP4 inference..."

# 1. GPU Persistence Mode + Power Limit
nvidia-smi -pm 1 >/dev/null 2>&1 || true
GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 4)
for ((g=0; g<GPU_COUNT; g++)); do
  nvidia-smi -i "$g" -pl "${POWER_LIMIT_W}" >/dev/null 2>&1 || nvidia-smi -i "$g" -pl 250 >/dev/null 2>&1 || true
done

# 2. CPU performance governor & disable deep C-states (>C1) for <2us host-mailbox latency
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -w "$gov" ] && echo performance > "$gov" 2>/dev/null || true
done
for st in /sys/devices/system/cpu/cpu*/cpuidle/state[2-9]/disable; do
  [ -w "$st" ] && echo 1 > "$st" 2>/dev/null || true
done

# 3. Kernel VM / Transparent Huge Pages / Scheduler / Storage tuning for DDR4 Engram & Pinned UVA
sysctl -w vm.swappiness=1 >/dev/null 2>&1 || true
sysctl -w vm.watermark_boost_factor=0 >/dev/null 2>&1 || true
sysctl -w kernel.sched_autogroup_enabled=0 >/dev/null 2>&1 || true
[ -w /sys/kernel/mm/transparent_hugepage/enabled ] && echo always > /sys/kernel/mm/transparent_hugepage/enabled || true
for q in /sys/block/nvme*/queue/iostats /sys/block/sd*/queue/iostats; do
  [ -w "$q" ] && echo 0 > "$q" 2>/dev/null || true
done
if command -v nvme >/dev/null 2>&1; then
  for dev in /dev/nvme[0-9]; do
    [ -c "$dev" ] && nvme set-feature "$dev" -f 0x0c -v 0 >/dev/null 2>&1 || true
  done
fi

# 4. Report PCIe MaxReadReq across detected NVIDIA GPUs
if command -v lspci >/dev/null 2>&1; then
  for b in $(lspci -D | awk '/NVIDIA.*3D|NVIDIA.*VGA/{print $1}'); do
    mrrs=$(lspci -vv -s "$b" 2>/dev/null | grep -o 'MaxReadReq [0-9]*' | head -n 1 || true)
    echo "  GPU $b: ${mrrs:-unknown}"
  done
fi

echo "[HuaTeng hw-tune] Done."
