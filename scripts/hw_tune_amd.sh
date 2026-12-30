#!/usr/bin/env bash
set -euo pipefail

# HuaTeng — AMD ROCm RDNA 3 (gfx1100) Host & GPU Hardware Tuning Script
# Optimized for 2x / 3x / 4x AMD Radeon RX 7900 XTX 24GB on EPYC / PCIe 4.0 x16 hosts.
# Run with root privileges before launching the inference server.

echo "[HuaTeng hw-tune-amd] Optimizing AMD RDNA 3 (RX 7900 XTX) host for peak PCIe 4.0 & MoE throughput..."

# 1. Lock AMD GPU DPM performance level to 'high' (prevents 96 MHz idle MCLK / 1000 MHz FCLK downclocking)
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --setperflevel high >/dev/null 2>&1 || true
  echo "  [GPU DPM] Locked performance level = high across all detected AMD GPUs:"
  rocm-smi --showperflevel --showclocks --showmaxpower 2>/dev/null | grep -E "GPU\[|Performance Level|fclk|mclk|sclk|socclk|Max Graphics Package Power" || true
else
  echo "  [WARN] rocm-smi not found; skipping GPU DPM lock."
fi

# 2. CPU performance governor & disable deep C-states (>C1) for low-jitter PCIe spin-AllReduce & Engram
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -w "$gov" ] && echo performance > "$gov" 2>/dev/null || true
done
for st in /sys/devices/system/cpu/cpu*/cpuidle/state[2-9]/disable; do
  [ -w "$st" ] && echo 1 > "$st" 2>/dev/null || true
done

# 3. Kernel VM / Transparent Huge Pages / Scheduler tuning for 118 GiB DDR4 Engram & Mapped Pinned MoE
sysctl -w vm.swappiness=1 >/dev/null 2>&1 || true
sysctl -w kernel.sched_autogroup_enabled=0 >/dev/null 2>&1 || true
[ -w /sys/kernel/mm/transparent_hugepage/enabled ] && echo always > /sys/kernel/mm/transparent_hugepage/enabled || true

# 4. Report PCIe Link Speed/Width, MaxReadReq & Resizable BAR across AMD GPUs
if command -v lspci >/dev/null 2>&1; then
  echo "  [PCIe Topology] Detected AMD Radeon GPUs:"
  for b in $(lspci -D | awk '/AMD\/ATI.*(Navi 31|7900|VGA|Display)/ && $1 ~ /\.0$/{print $1}'); do
    lnk=$(lspci -vv -s "$b" 2>/dev/null | grep -o 'LnkSta:.*Width x[0-9]*' | head -n 1 || true)
    mrrs=$(lspci -vv -s "$b" 2>/dev/null | grep -o 'MaxReadReq [0-9]*' | head -n 1 || true)
    bar0=$(lspci -vv -s "$b" 2>/dev/null | grep -E 'Region 0:.*size=' | head -n 1 | sed 's/^[[:space:]]*//' || true)
    echo "    GPU $b: ${lnk:-unknown} | ${mrrs:-unknown} | ${bar0:-BAR unknown}"
  done
fi

echo "[HuaTeng hw-tune-amd] Done."
