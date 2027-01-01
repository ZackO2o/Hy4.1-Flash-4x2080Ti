#!/usr/bin/env bash
set -euo pipefail

# HuaTeng — AMD ROCm RDNA 3 (gfx1100) Host & GPU Hardware Tuning Script
# Optimized for 2x / 3x / 4x AMD Radeon RX 7900 XTX 24GB on EPYC / PCIe 4.0 x16 hosts.
# Run with root privileges before launching the inference server.

echo "[HuaTeng hw-tune-amd] Optimizing AMD RDNA 3 (RX 7900 XTX) host for peak PCIe 4.0 & MoE throughput..."

# 1. Disable PCIe runtime PM sleep + unlock 350W max cap + COMPUTE profile + DPM 'high'
for d in /sys/class/drm/card*/device; do
  [ -w "$d/power/control" ] && echo on > "$d/power/control" 2>/dev/null || true
done
for d in /sys/class/drm/card*/device/hwmon/hwmon*; do
  if [ -r "$d/power1_cap_max" ] && [ -w "$d/power1_cap" ]; then
    pmax=$(cat "$d/power1_cap_max" 2>/dev/null || true)
    [ -n "$pmax" ] && echo "$pmax" > "$d/power1_cap" 2>/dev/null || true
  fi
done
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --setprofile 4 >/dev/null 2>&1 || true
  # Keep DPM 'high' across all GPUs so sclk boosts freely to ~2.9 GHz (manual mode caps sclk at 2070 MHz!)
  rocm-smi --setperflevel high >/dev/null 2>&1 || true
  for d in /sys/class/drm/card*/device/power_dpm_force_performance_level; do
    [ -w "$d" ] && echo high > "$d" 2>/dev/null || true
  done
  echo "  [GPU DPM=high + COMPUTE + 350W Cap + RunPM=off] Locked across all detected AMD GPUs:"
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

# 3. Kernel VM / Memlock / Transparent Huge Pages / Scheduler / Storage tuning for 118 GiB DDR4 Engram & Mapped Pinned MoE
sysctl -w vm.swappiness=0 >/dev/null 2>&1 || true
sysctl -w vm.watermark_boost_factor=0 >/dev/null 2>&1 || true
sysctl -w kernel.sched_autogroup_enabled=0 >/dev/null 2>&1 || true
if [ -d /etc/security/limits.d ] && [ ! -f /etc/security/limits.d/99-huateng-memlock.conf ]; then
  printf '* soft memlock unlimited\n* hard memlock unlimited\n' > /etc/security/limits.d/99-huateng-memlock.conf 2>/dev/null || true
fi
ulimit -l unlimited 2>/dev/null || true
[ -w /sys/kernel/mm/transparent_hugepage/enabled ] && echo always > /sys/kernel/mm/transparent_hugepage/enabled || true
for q in /sys/block/nvme*/queue/iostats /sys/block/sd*/queue/iostats; do
  [ -w "$q" ] && echo 0 > "$q" 2>/dev/null || true
done
if command -v nvme >/dev/null 2>&1; then
  for dev in /dev/nvme[0-9]; do
    [ -c "$dev" ] && nvme set-feature "$dev" -f 0x0c -v 0 >/dev/null 2>&1 || true
  done
fi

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
