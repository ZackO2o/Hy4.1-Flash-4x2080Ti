#!/usr/bin/env python3
"""
HuaTeng 0-Spill SASS Audit Gate (cuobjdump --dump-sass).
Checks every compiled SM75 CUDA kernel in build/huateng for local/stack memory spills (LDL/STL).
"""

import subprocess
import sys
import re


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "/root/HuaTeng/build/huateng"
    out = subprocess.check_output(
        ["/usr/local/cuda/bin/cuobjdump", "--dump-sass", binary],
        text=True, errors="replace"
    )
    kernels = re.split(r"(?=\tFunction : )", out)
    total = 0
    spilled = []
    for k in kernels:
        m = re.search(r"Function : (\S+)", k)
        if not m:
            continue
        name = m.group(1)
        total += 1
        ldl = len(re.findall(r"\bLDL\b", k))
        stl = len(re.findall(r"\bSTL\b", k))
        if ldl > 0 or stl > 0:
            spilled.append((name, ldl, stl))
    print(f"[HuaTeng SASS Audit] Audited {total} SM75 kernels in {binary}")
    if spilled:
        for name, ldl, stl in spilled:
            print(f"  [SPILL] {name}: LDL={ldl}, STL={stl}")
        sys.exit(1)
    else:
        print(f"  PASS: {total}/{total} kernels strictly 0 LOCAL / 0 STACK spills!")


if __name__ == "__main__":
    main()
